from typing import List, Dict, Optional
import logging
from app.config import get_settings
from app.services.ollama_client import OllamaClient

logger = logging.getLogger(__name__)
settings = get_settings()


class LLMService:
    def __init__(self):
        self.provider = settings.llm_provider.lower()
        
        if self.provider == "ollama":
            self.client = OllamaClient()
            logger.info("Using Ollama for LLM")
        elif self.provider == "openai":
            from openai import OpenAI
            self.client = OpenAI(api_key=settings.openai_api_key)
            self.model = settings.openai_model
            logger.info("Using OpenAI for LLM")
        else:
            raise ValueError(f"Unknown LLM provider: {self.provider}")
    
    def generate_response(
        self,
        query: str,
        context_chunks: List[Dict[str, str]],
    ) -> Dict[str, str]:
        """
        Generate a response using RAG.
        """
        try:
            context = self._build_context(context_chunks)
            answer = self._generate_answer(query, context)
            
            result = {"answer": answer}
            
            return result
            
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            raise
    
    def _build_context(self, context_chunks: List[Dict[str, str]]) -> str:
        """Build a formatted context string from retrieved chunks."""
        if not context_chunks:
            return "No relevant context found."
        
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            text = chunk.get('text', '')
            metadata = chunk.get('metadata', {})
            source = metadata.get('source', 'Unknown')
            
            context_parts.append(f"[Source {i}: {source}]\n{text}\n")
        
        return "\n".join(context_parts)
    
    def _generate_answer(self, query: str, context: str) -> str:
        """Generate an answer using the LLM with RAG context."""
        
        system_prompt = """You are a helpful AI assistant that answers questions concisely based on the provided context.

Instructions:
- Answer the question using the information from the provided context.
- Give short answers and use bullet points.
- Avoid repetition, unnecessary elaboration, or long examples.
- If the context doesn't contain enough information, say so clearly in exactly 2 sentences.
- Use a professional, clear tone."""

        user_prompt = f"""Context from knowledge base:

{context}

---

Question: {query}

Please provide a clear, well-structured answer based on the context above."""

        try:
            if self.provider == "ollama":
                # Use chat format for Ollama
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ]
                return self.client.chat(messages, temperature=0.7, max_tokens=1000)
            
            elif self.provider == "openai":
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.7,
                    max_tokens=1000
                )
                return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"Error calling LLM API: {str(e)}")
            raise
    
#     def summarize_document(self, text: str, max_length: int = 200) -> str:
#         """Generate a summary of a document."""
#         if len(text.split()) <= max_length:
#             return text
        
#         prompt = f"""Summarize the following text in {max_length} words or less. 
# Focus on the main points and key information.

# Text:
# {text[:4000]}

# Summary:"""

#         try:
#             if self.provider == "ollama":
#                 messages = [
#                     {
#                         "role": "system",
#                         "content": "You are a helpful assistant that creates concise, informative summaries."
#                     },
#                     {"role": "user", "content": prompt}
#                 ]
#                 return self.client.chat(messages, temperature=0.5, max_tokens=300)
            
#         except Exception as e:
#             logger.error(f"Error summarizing document: {str(e)}")
#             words = text.split()[:max_length]
#             return ' '.join(words) + '...'