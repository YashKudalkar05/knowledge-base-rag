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
        include_diagram: bool = True
    ) -> Dict[str, str]:
        """
        Generate a response using RAG with optional diagram generation.
        """
        try:
            context = self._build_context(context_chunks)
            answer = self._generate_answer(query, context)
            
            result = {"answer": answer}
            
            if include_diagram:
                diagram = self._generate_diagram(query, answer, context)
                if diagram:
                    result["diagram"] = diagram
            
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
        
        system_prompt = """You are a helpful AI assistant that answers questions based on the provided context.

Instructions:
- Answer the question using ONLY the information from the provided context
- Be concise but comprehensive
- If the context doesn't contain enough information, say so clearly
- Cite which source number(s) you're using when relevant
- Use a professional, clear tone
- Format your answer with proper paragraphs and bullet points when appropriate"""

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
    
    def _generate_diagram(
        self,
        query: str,
        answer: str,
        context: str
    ) -> Optional[str]:
        """Generate a Mermaid diagram based on the query and answer."""
        
        if not self._should_generate_diagram(query, answer):
            return None
        
        diagram_prompt = f"""Based on the following question and answer, generate a Mermaid diagram that visualizes the key concepts, relationships, or processes.

Question: {query}

Answer: {answer}

Create a Mermaid diagram that best represents the information. Choose the most appropriate diagram type:
- Use 'graph TD' or 'graph LR' for concept relationships, hierarchies, or processes
- Use 'sequenceDiagram' for interactions or workflows
- Use 'flowchart TD' for decision flows or procedures

Requirements:
1. Return ONLY the Mermaid syntax, no explanations or markdown code blocks
2. Keep it simple and clear (max 10-12 nodes)
3. Use descriptive labels
4. Ensure the diagram adds value

If no meaningful diagram can be created, respond with just: NO_DIAGRAM"""

        try:
            if self.provider == "ollama":
                messages = [
                    {
                        "role": "system",
                        "content": "You are an expert at creating clear, informative Mermaid diagrams. Output only valid Mermaid syntax."
                    },
                    {"role": "user", "content": diagram_prompt}
                ]
                diagram = self.client.chat(messages, temperature=0.5, max_tokens=800)
            
            elif self.provider == "openai":
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are an expert at creating clear, informative Mermaid diagrams."
                        },
                        {"role": "user", "content": diagram_prompt}
                    ],
                    temperature=0.5,
                    max_tokens=800
                )
                diagram = response.choices[0].message.content.strip()
            
            if diagram == "NO_DIAGRAM" or not diagram:
                return None
            
            diagram = self._clean_diagram_syntax(diagram)
            
            if self._is_valid_mermaid(diagram):
                return diagram
            
            return None
            
        except Exception as e:
            logger.error(f"Error generating diagram: {str(e)}")
            return None
    
    def _should_generate_diagram(self, query: str, answer: str) -> bool:
        """Determine if a diagram would be valuable."""
        diagram_keywords = [
            'process', 'workflow', 'steps', 'how', 'relationship',
            'structure', 'architecture', 'flow', 'sequence', 'hierarchy',
            'compare', 'difference', 'components', 'system',
            'diagram', 'visualize', 'explain'
        ]
        
        query_lower = query.lower()
        answer_lower = answer.lower()
        
        for keyword in diagram_keywords:
            if keyword in query_lower or keyword in answer_lower:
                return True
        
        if len(answer.split()) < 30:
            return False
        
        return False
    
    def _clean_diagram_syntax(self, diagram: str) -> str:
        """Clean up Mermaid diagram syntax."""
        diagram = diagram.replace('```mermaid', '').replace('```', '')
        diagram = '\n'.join(line.strip() for line in diagram.split('\n'))
        return diagram.strip()
    
    def _is_valid_mermaid(self, diagram: str) -> bool:
        """Basic validation of Mermaid syntax."""
        if not diagram:
            return False
        
        valid_starts = [
            'graph', 'flowchart', 'sequenceDiagram',
            'classDiagram', 'stateDiagram', 'erDiagram',
            'gantt', 'pie', 'journey'
        ]
        
        first_line = diagram.split('\n')[0].strip()
        return any(first_line.startswith(start) for start in valid_starts)
    
    def summarize_document(self, text: str, max_length: int = 200) -> str:
        """Generate a summary of a document."""
        if len(text.split()) <= max_length:
            return text
        
        prompt = f"""Summarize the following text in {max_length} words or less. 
Focus on the main points and key information.

Text:
{text[:4000]}

Summary:"""

        try:
            if self.provider == "ollama":
                messages = [
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that creates concise, informative summaries."
                    },
                    {"role": "user", "content": prompt}
                ]
                return self.client.chat(messages, temperature=0.5, max_tokens=300)
            
            elif self.provider == "openai":
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a helpful assistant that creates concise, informative summaries."
                        },
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.5,
                    max_tokens=300
                )
                return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"Error summarizing document: {str(e)}")
            words = text.split()[:max_length]
            return ' '.join(words) + '...'