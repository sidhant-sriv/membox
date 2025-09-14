import asyncio
import logging
import os
from datetime import datetime, timezone
from logging import INFO

from dotenv import load_dotenv

from graphiti_core import Graphiti
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
from graphiti_core.nodes import EpisodeType

#################################################
# CONFIGURATION
#################################################
# Set up logging and environment variables for
# connecting to Neo4j database
#################################################

# Configure logging
logging.basicConfig(
    level=INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)

load_dotenv()

# Neo4j connection parameters
neo4j_uri = os.environ.get('NEO4J_URI', 'bolt://localhost:7687')
neo4j_user = os.environ.get('NEO4J_USER', 'neo4j')
neo4j_password = os.environ.get('NEO4J_PASSWORD', 'your_password')

if not neo4j_uri or not neo4j_user or not neo4j_password:
    raise ValueError('NEO4J_URI, NEO4J_USER, and NEO4J_PASSWORD must be set')

llm_config = LLMConfig(
    api_key="doesnotmatter",  # Not used in this example
    model="qwen2.5:14b",
    base_url="http://localhost:11434/v1",
)

llm_client = OpenAIGenericClient(config=llm_config)

embedder = OpenAIEmbedder(
    config=OpenAIEmbedderConfig(
        api_key="doesnotmatter",  # Not used in this example
        model="bge-m3",
        embedding_dim=1024,
        base_url="http://localhost:11434/v1",
    )
)
# Create a Neo4j driver with custom database name
graphiti = Graphiti(
    neo4j_uri,
    neo4j_user,
    neo4j_password,
    llm_client=llm_client,
    embedder=embedder,
    cross_encoder=OpenAIRerankerClient(client=llm_client, config=llm_config),
)


async def main():
    #################################################
    # INITIALIZATION
    #################################################
    # Connect to Neo4j and set up Graphiti indices
    # This is required before using other Graphiti
    # functionality
    #################################################

    try:
        # Initialize the graph database with graphiti's indices. This only needs to be done once.
        await graphiti.build_indices_and_constraints()
        logger.info("Graphiti indices and constraints built successfully")

        print("Welcome to Membox - Your Memory Management System")
        print("Enter your thoughts, experiences, or information to store:")
        
        while True:
            user_input = input("\n> ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not user_input:
                print("Please enter some text or 'quit' to exit.")
                continue
            
            try:
                await graphiti.add_episode(
                    name=f"Memory Entry - {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}",
                    episode_body=user_input,
                    source=EpisodeType.text,
                    reference_time=datetime.now(timezone.utc),
                    source_description="User inputted text from CLI"
                )
                print("✓ Memory stored successfully!")
                logger.info(f"Memory stored: {user_input[:50]}...")
            except Exception as e:
                print(f"✗ Error storing memory: {e}")
                logger.error(f"Error storing memory: {e}")
    
    finally:
        #################################################
        # CLEANUP
        #################################################
        # Always close the connection to Neo4j when
        # finished to properly release resources
        #################################################
        
        # Close the connection
        await graphiti.close()
        logger.info("Connection closed")

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())