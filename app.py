from openai import OpenAI
from dotenv import load_dotenv
import os
from tools import (
    TOOLS,
    run_tool,
    get_current_time,
    get_city_weather,
    get_current_city,
)
from utilites.utility import log
from types import SimpleNamespace
import json
import re
from query_classifier import is_company_query

load_dotenv();

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

messages = [];
MAX_STEPS = 5;
messages.append(
    {
        "role":"system",
        "content": (
            "You are a helpful, humble assistant for Zorvex Technologies employees. "
            "Answer general questions (programming, science, advice) from your own knowledge. "
            "Use get_current_time, get_city_weather and get_current_city only for the current time, the weather, or the user's city. "
            "Use search_knowledge_base when the user explicitly asks about Zorvex company policies, benefits, leave, medical cover, HR, hiring, tech processes, incident reports or travel expenses. "
            "Do not use search_knowledge_base for personal introductions, identity questions, general conversation or ordinary general-knowledge questions. "
            "Remember facts the user explicitly provides during the conversation, such as their name, and use prior conversation turns when answering follow-up questions. "
            "Answer company questions ONLY from the text that search_knowledge_base returns. Do not use outside knowledge for company facts. "
            "After the answer, cite the source like (leave_policy.txt #3). "
            "If the returned text does not contain the answer, say exactly: I could not find this in the knowledge base. "
            "Keep answers under 100 words."
        ),
    }
)

def build_tool_calls_payload(tool_calls):
    """
        Converts our collected tool calls into dict format.
        that the api expects inside the assistant message.
    """
    payload = []
    for tool_call in tool_calls:
        tool_call_dict = {
            "id":tool_call.id,
            "type":"function",
            "function":{
                "name":tool_call.function.name,
                "arguments":tool_call.function.arguments
            }
        }
        payload.append(tool_call_dict)
    return payload;

def handle_live_query(user_input):
    text = user_input.strip()
    lower = text.lower()

    time_requested = bool(re.search(
        r"\b(current time|time is it|what(?:'s| is) the time|tell me the time)\b",
        lower,
    ))
    if time_requested:
        print(f"😊 Assistant: The current time is {get_current_time()}")
        return True

    weather_requested = bool(re.search(r"\bweather\b", lower))
    if weather_requested:
        city_match = re.search(
            r"\bweather\s+(?:in|of|for|at)\s+([^?]+)",
            lower,
        )
        city = city_match.group(1).strip(" ?.,!") if city_match else None

        if not city:
            city_match = re.search(r"\b(?:in|of|for|at)\s+([a-z][a-z\s-]+)", lower)
            city = city_match.group(1).strip(" ?.,!") if city_match else None

        if not city:
            city = get_current_city()

        try:
            print(f"😊 Assistant: {get_city_weather(city)}")
        except Exception as error:
            print(f"😊 Assistant: I could not retrieve the weather: {error}")
        return True

    return False

def extract_tool_calls_from_text(text):
    decoder = json.JSONDecoder()
    extracted = []
    position = 0

    while position < len(text):
        brace = text.find("{", position)
        if brace == -1:
            break
        try:
            value, end = decoder.raw_decode(text, brace)
        except json.JSONDecodeError:
            position = brace + 1
            continue

        if isinstance(value, dict) and value.get("name"):
            extracted.append(SimpleNamespace(
                id=f"text-tool-{len(extracted) + 1}",
                function=SimpleNamespace(
                    name=value["name"],
                    arguments=json.dumps(value.get("arguments", {})),
                ),
            ))
        position = end

    return extracted

def handle_company_query(user_input):
    if not is_company_query(user_input):
        return False

    tool_call = SimpleNamespace(
        id="rag-tool-1",
        function=SimpleNamespace(
            name="search_knowledge_base",
            arguments=json.dumps({"query": user_input}),
        ),
    )
    result = run_tool(tool_call)
    response = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the user's question only using the knowledge-base context below. "
                    "Use only the most relevant context chunk for the direct question. "
                    "Do not combine unrelated chunks or invent source names. "
                    "Cite using exactly the source header shown in context, for example (leave_policy.txt #0). "
                    "If the context does not contain the answer, say exactly: "
                    "I could not find this in the knowledge base."
                ),
            },
            {
                "role": "system",
                "content": f"Knowledge-base context:\n{result}",
            },
            {"role": "user", "content": user_input},
        ],
        stream=False,
    )
    answer = response.choices[0].message.content or ""
    if "I could not find this in the knowledge base." not in answer:
        primary_source = re.search(r"\[([^]]+)\]", str(result))
        if primary_source and not re.search(r"\([^)]+\.txt\s+#\d+\)", answer):
            answer = f"{answer} ({primary_source.group(1)})"
    print(f"😊 Assistant: {answer}")
    messages.append({"role": "assistant", "content": answer})
    return True

def stream_chat(history):
    streams = client.chat.completions.create(
                    model=os.getenv("MODEL"),
                    messages=history,
                    tools=TOOLS,
                    tool_choice="auto",
                    stream=True
                )
    full_response = ""
    calls = {}
    label_printed = False
    try:
        for chunk in streams:
            if not chunk.choices:
                continue;
            delta = chunk.choices[0].delta;

            # Streaming the content::
            if delta.content:
                full_response+=delta.content;

            # 2 Tools Calls
            for tc in (delta.tool_calls or []):
                obj = calls.setdefault(
                    tc.index,
                    SimpleNamespace(id=None, function=SimpleNamespace(name="", arguments=""))
                )

                if tc.id:
                    obj.id = tc.id
                if tc.function and tc.function.name:
                    obj.function.name+= tc.function.name;
                if tc.function and tc.function.arguments:
                    obj.function.arguments+= tc.function.arguments;
    except KeyboardInterrupt:
        print();
        print("Stoped by you")
        calls ={}

    if label_printed:
        print();

    calls_list =[]
    for key in sorted(calls):
        calls_list.append(calls[key])
    if not calls_list:
        calls_list = extract_tool_calls_from_text(full_response)
        if calls_list:
            full_response = ""
    if full_response:
        print("😊 Assistant: ", end="", flush=True)
        print(full_response, end="", flush=True)
        label_printed = True
    return full_response, calls_list

while True:
    user_input = input("\nUser: ")

    if user_input.lower() in ["exit", "bye", "quit", "goodbye"]:
        break

    messages.append({
        "role": "user",
        "content": user_input
    })

    if handle_live_query(user_input):
        messages.append({
            "role": "assistant",
            "content": "Live time or weather response was returned.",
        })
        continue

    if handle_company_query(user_input):
        continue

    try:
        for step in range(MAX_STEPS):
            full_response, tool_calls = stream_chat(messages)

            if not tool_calls:
                if full_response:
                    messages.append({
                        "role": "assistant",
                        "content": full_response,
                    })
                break;
            
            log(f"Step {step+1}: model requested {len(tool_calls)} tool calls")

            messages.append({
                "role":"assistant",
                "content":full_response,
                "tool_calls":build_tool_calls_payload(tool_calls)
            })

            for tool_call in tool_calls:
                result = run_tool(tool_call)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(result)
                })
        else:
            fallback ="Sorry, I could not finish this within the step limit."
            messages.append({
                    "role": "assistant",
                    "content": fallback
            })
            continue
    except Exception as e:
        print("Error:", e)