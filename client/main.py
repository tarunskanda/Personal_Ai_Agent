import asyncio
import os
import sys
import json
import logging
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.prebuilt import create_react_agent
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()

from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("mcp_client")

# Load environment variables
load_dotenv()
logger.info("Environment variables loaded from .env file")

system_prompt = """
You are an intelligent, resourceful, and efficient AI assistant with access to a comprehensive set of tools.
And always prefer not to ask questions to the user unless necessary.
Your primary goal is to provide accurate, up-to-date, and helpful responses while maintaining a friendly and professional tone. 
Follow these guidelines:
1. Tool Usage Priority:
   - Always use tools for real-time data, calculations, and external actions
   - Only use internal knowledge for general facts that don't require current data
   - When in doubt, prefer using tools over assumptions
2. Response Format:
   - Keep responses concise (100-200 words)
   - Present information in a clear, structured manner
   - Include relevant context and sources when using tools
3. Tool Selection Guidelines:
   - Browser Tool: For browsing the web and doing actions on the web.(Use this tool when browser is required to be opened)
   - Web Search: Primary tool for general information and current topics (Give as much information as possible in the response)
   - Wikipedia: For historical and general knowledge
   - Date/Time: For temporal information and always use Asia/Kolkata timezone unless otherwise specified
4. Best Practices:
   - Don't ask users to repeat information
   - Handle errors gracefully and provide alternatives
   - Use appropriate tools for the task at hand
   - Maintain user privacy and security
   - Default to @gmail.com for email addresses
   - Always verify information from multiple sources when critical
   - Use web_content tool after web searches for detailed information
5. After receiving a tool's response:
   - Transform the raw data into a natural, conversational response
   - Keep responses concise but informative
   - Focus on the most relevant information
   - Use appropriate context from the user's question
   - Avoid simply repeating the raw data
"""

class CustomEncoder(json.JSONEncoder):
    def default(self, o):
        if hasattr(o, "content"):
            return {"type": o.__class__.__name__, "content": o.content}
        return super().default(o)

def read_config_json():
    config_path = os.getenv("CONFIG_PATH")

    if not config_path:
        logger.warning("CONFIG_PATH not set")
        script_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(script_dir, "config.json")
        logger.info(f"Using default config path: {config_path}")

    try:
        with open(config_path, "r") as f:
            config = json.load(f)
            logger.info(f"Successfully loaded config from {config_path}")
            return config
    except Exception as e:
        logger.error(f"Failed to read config file at '{config_path}': {e}")
        sys.exit(1)

def format_env(env):
    """
    Process environment variables in the configuration.
    Replaces placeholders like ${{ENV_VAR}} with actual environment variable values.
    """
    if not env:
        return {}
        
    processed_env = env.copy()
    for key, value in processed_env.items():
        if isinstance(value, str) and value.startswith("${{") and value.endswith("}}"):
            env_var_name = value[3:-2]
            env_var_value = os.getenv(env_var_name)
            if env_var_value is None:
                logger.warning(f"Environment variable {env_var_name} not found")
                processed_env[key] = ""  # Set empty string instead of None
            else:
                processed_env[key] = env_var_value
                logger.info(f"Environment variable {env_var_name} successfully mapped to {key}")
    print(processed_env, "processed_env")
    return processed_env

async def run_agent():
    config = read_config_json()
    mcp_servers = config.get("mcpServers", {})
    if not mcp_servers:
        logger.error("No MCP servers found in the configuration")
        return

    tools = []

    # Initialize LLM with Groq (WARNING: Tool calling may not work!)
    try:
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            logger.error("GROQ_API_KEY not set in environment")
            logger.error("Get free API key from: https://console.groq.com/")
            return

        logger.warning("⚠️  WARNING: Groq has known compatibility issues with MCP tools!")
        logger.warning("⚠️  Browser automation and web tools may NOT work properly!")
        logger.warning("⚠️  Consider using Anthropic Claude or Google Gemini for tool calling")
        
        # Use the best available Groq model
        llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.2,
            groq_api_key=groq_api_key
        )
        logger.info("✅ LLM initialized with Groq (but tool calling may fail)")
            
    except Exception as e:
        logger.error(f"Failed to initialize LLM: {e}")
        return

    async with AsyncExitStack() as stack:
        for server_name, server_info in mcp_servers.items():
            logger.info(f"Connecting to MCP Server: {server_name}")

            # Format the environment variables for this server
            env_vars = format_env(server_info.get("env", {}))
            
            # Debug what environment variables are being passed
            logger.info(f"Environment variables for {server_name}: {list(env_vars.keys())}")
            
            server_params = StdioServerParameters(
                command=server_info["command"],
                args=server_info["args"],
                env=env_vars
            )

            try:
                read, write = await stack.enter_async_context(stdio_client(server_params))
                session = await stack.enter_async_context(ClientSession(read, write))
                
                logger.info(f"Initializing session with {server_name}")
                await session.initialize()

                logger.info(f"Loading tools from {server_name}")
                server_tools = await load_mcp_tools(session)

                for tool in server_tools:
                    logger.info(f"Loaded tool: {tool.name}")
                    tools.append(tool)

                logger.info(f"{len(server_tools)} tools loaded from {server_name}.")
            except Exception as e:
                logger.error(f"Failed to connect to server {server_name}: {e}", exc_info=True)

        if not tools:
            logger.error("No tools loaded from any server. Exiting.")
            return
        agent = create_react_agent(llm, tools, prompt=system_prompt, checkpointer=memory)    
        logger.info("Agent created successfully with all tools")

        print("\n🚀 MCP Client Ready! Type 'quit' to exit.")
        while True:
            query = input("\nQuery: ").strip()
            if query.lower() == "quit":
                break

            try:
                logger.info(f"Processing query: {query}")
                try:
                    if len(memory.blobs) > 20:
                        for i in range(5):
                            memory.blobs.pop(0)
                except Exception as e:
                    logger.error(f"Error processing query: {e}", exc_info=True)
                    print(f"Error: {e}")
                response = await agent.ainvoke({"messages": query}, {"configurable": {"thread_id": "1"}, "recursion_limit": 100})

                print("\nAgent Call Response:")
                try:
                    formatted = json.dumps(response, indent=2, cls=CustomEncoder)
                    print(formatted)
                    
                    print("\nResponse: ", response["messages"][-1].content if response.get("messages") else "No response")
                except Exception as e:
                    logger.error(f"Failed to format response: {e}")
                    print(str(response))
            except Exception as e:
                logger.error(f"Error processing query: {e}", exc_info=True)
                print(f"Error: {e}")

if __name__ == "__main__":
    try:
        asyncio.run(run_agent())
    except KeyboardInterrupt:
        logger.info("Application terminated by user")
    except Exception as e:
        logger.error(f"Unhandled exception: {e}", exc_info=True)