from datetime import datetime
from dotenv import load_dotenv
import os
import requests
import json
from utilites.utility import log
from rag import search
load_dotenv();

def get_current_time():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S');
def get_city_weather(city):
    weather_url = os.getenv("WEATHER_URL", "https://wttr.in").rstrip("/")
    url = f"{weather_url}/{requests.utils.quote(city)}?format=3"
    response = requests.get(url,  timeout=10)
    response.raise_for_status();
    return response.text

def get_current_city():
    return "sahaswan Uttar Pradesh India"

def search_knowledge_base(query):
    results = search(query, top_k=2)

    log(f"📚 Knowledge base search: {query}")
    for r in results:
        log(f"   {r['score']:.2f} - {r['source']} #{r['chunk_id']}")

    blocks = []
    for r in results:
        sourceFileName = r['source']
        chunkId        = r['chunk_id']
        chunkText      = r['text']

        header = f"[{sourceFileName} #{chunkId}]"
        block  = f"{header}\n{chunkText}"
        blocks.append(block)

    return "\n\n".join(blocks)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Returns the current date and time as formatted string.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_city_weather",
            "description": "Returns the current weather for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city":{
                        "type":"string",
                        "description":"City to get the weather for."
                    }
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_city",
            "description": "Returns the current city of user, if user is asking like 'my current location' 'my location' 'my city'  'my current city'.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description" : "Searches the Zorvex Technologies company knowledge base: leave, medical, HR, hiring, tech, incident "
                            "reports and travel expense policies. Use it only for explicit questions about company policies or documents, "
                            "not for personal introductions or general conversation. "
                            "Returns the most relevant passages with their source.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The user's question, rewritten as a short, self-contained search query.",
                    }
                },
                "required": ["query"],
            },
        },
    },
]


FUNCTION_NAME_TO_MAP = {
    "get_current_time": get_current_time,
    "get_city_weather": get_city_weather,
    "get_current_city": get_current_city,
    "search_knowledge_base": search_knowledge_base,
}


def run_tool(tool_call):
    func_name = tool_call.function.name
    func_args = {}
    try:
        fn = FUNCTION_NAME_TO_MAP.get(func_name)
        func_args = json.loads(tool_call.function.arguments);
        log(f"✅ {func_name} ({func_args})")
        result = fn(**func_args);
    except Exception as e:
        result = f"Error while running {func_name}:{e}"
    log(f" ➡ {result}")
    return result;

