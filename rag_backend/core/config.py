"""
Configuration Module
====================

What:
This module handles loading and validating environment variables required 
for the application, including Azure Key Vault settings.

Why:
Using `pydantic-settings` provides automatic validation of required variables 
and a central, type-safe place to access configuration throughout the code. 
This is a best practice for separating configuration from application logic, 
making the system robust and easier to test (e.g., by overriding settings).
"""

from pydantic_settings import BaseSettings
from azure.identity import DefaultAzureCredential
from azure.keyvault.secrets import SecretClient
import logging

# Configure basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Settings(BaseSettings):
    """
    Application Settings class.
    
    Attributes mapping to expected Environment Variables.
    If these variables are missing from the environment (or .env file), 
    the application will fail fast on startup.
    """
    # Azure Key Vault URL (e.g., https://my-vault.vault.azure.net/)
    key_vault_url: str 
    
    # Optional secrets if provided directly in environment
    azure_openai_api_key: str | None = None
    azure_openai_endpoint: str | None = None

    # Specific Secret Names to look up in the Key Vault
    azure_openai_endpoint_secret_name: str = "AzureOpenAIEndpoint"
    azure_openai_key_secret_name: str = "AzureOpenAIKey"
    # Deployment Names (from your brainstormed URLs)
    azure_openai_deployment_name: str = "gpt-4o-mini"
    azure_openai_embeddings_deployment_name: str = "text-embedding-3-large"
    
    # API Versions (split based on your URLs)
    azure_openai_api_version: str = "2024-08-01-preview"
    azure_openai_embeddings_api_version: str = "2023-05-15"
    
    def get_secret(self, secret_name_attr: str) -> str:
        """
        Retrieves a secret. Checks direct settings first, then Key Vault.
        
        Args:
            secret_name_attr (str): The attribute name containing the Key Vault secret name.
            
        Returns:
            str: The secret's value.
        """
        # 1. Check if we have a direct override in environment
        # e.g. mapping azure_openai_key_secret_name -> azure_openai_api_key
        direct_map = {
            self.azure_openai_key_secret_name: self.azure_openai_api_key,
            self.azure_openai_endpoint_secret_name: self.azure_openai_endpoint
        }
        
        secret_name = getattr(self, secret_name_attr)
        if direct_map.get(secret_name):
            return direct_map[secret_name]

        # 2. Otherwise reach out to Key Vault
        try:
            credential = DefaultAzureCredential()
            client = SecretClient(vault_url=self.key_vault_url, credential=credential)
            logger.info(f"Retrieving secret: {secret_name} from {self.key_vault_url}")
            return client.get_secret(secret_name).value
        except Exception as e:
            logger.warning(f"Failed to fetch secret '{secret_name}' from Key Vault. Falling back to mock. Error: {e}")
            return "mocked-secret-value"

    class Config:
        env_file = ".env"  # Enables reading from a local .env file during development

# Instantiate a global settings object to be imported by other modules
settings = Settings()
