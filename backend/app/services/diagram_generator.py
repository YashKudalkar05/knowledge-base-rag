from typing import Optional, Dict
import re
import logging

logger = logging.getLogger(__name__)

class DiagramGenerator:
    """Helper class for working with Mermaid diagrams."""
    
    @staticmethod
    def validate_mermaid_syntax(diagram: str) -> tuple[bool, Optional[str]]:
        """
        Validate Mermaid diagram syntax.
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        if not diagram or not diagram.strip():
            return False, "Empty diagram"
        
        # Check for valid diagram type
        valid_types = [
            'graph', 'flowchart', 'sequenceDiagram',
            'classDiagram', 'stateDiagram', 'erDiagram',
            'gantt', 'pie', 'journey', 'gitGraph'
        ]
        
        first_line = diagram.strip().split('\n')[0].strip()
        
        if not any(first_line.startswith(dt) for dt in valid_types):
            return False, f"Invalid diagram type. Must start with one of: {', '.join(valid_types)}"
        
        # Basic syntax checks
        if diagram.count('[') != diagram.count(']'):
            return False, "Mismatched square brackets"
        
        if diagram.count('(') != diagram.count(')'):
            return False, "Mismatched parentheses"
        
        if diagram.count('{') != diagram.count('}'):
            return False, "Mismatched curly braces"
        
        return True, None
    
    @staticmethod
    def get_diagram_metadata(diagram: str) -> Dict[str, str]:
        """Extract metadata about a Mermaid diagram."""
        lines = diagram.strip().split('\n')
        first_line = lines[0].strip()
        
        # Determine diagram type
        diagram_type = "unknown"
        for dt in ['graph', 'flowchart', 'sequenceDiagram', 'classDiagram', 
                   'stateDiagram', 'erDiagram', 'gantt', 'pie', 'journey']:
            if first_line.startswith(dt):
                diagram_type = dt
                break
        
        # Determine direction for graph/flowchart
        direction = None
        if diagram_type in ['graph', 'flowchart']:
            if 'TD' in first_line or 'TB' in first_line:
                direction = "top-down"
            elif 'LR' in first_line:
                direction = "left-right"
            elif 'RL' in first_line:
                direction = "right-left"
            elif 'BT' in first_line:
                direction = "bottom-top"
        
        # Count nodes (rough estimate)
        node_count = len([line for line in lines if '-->' in line or '---' in line])
        
        return {
            "type": diagram_type,
            "direction": direction,
            "line_count": len(lines),
            "node_count": node_count
        }
    
    @staticmethod
    def create_sample_diagram(diagram_type: str = "graph") -> str:
        """Create a sample diagram for testing."""
        samples = {
            "graph": """graph TD
    A[Start] --> B{Is it working?}
    B -->|Yes| C[Great!]
    B -->|No| D[Debug]
    D --> A""",
            
            "sequence": """sequenceDiagram
    participant User
    participant System
    participant Database
    User->>System: Query request
    System->>Database: Fetch data
    Database-->>System: Return results
    System-->>User: Display answer""",
            
            "flowchart": """flowchart LR
    A[Input] --> B[Process]
    B --> C{Decision}
    C -->|Option 1| D[Output 1]
    C -->|Option 2| E[Output 2]"""
        }
        
        return samples.get(diagram_type, samples["graph"])


# Singleton instance
diagram_generator = DiagramGenerator()
