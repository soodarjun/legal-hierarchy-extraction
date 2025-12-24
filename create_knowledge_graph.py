import json
import networkx as nx
from pyvis.network import Network
import os

def create_knowledge_graph(json_path='hierarchy.json', output_path='knowledge_graph.html'):
    print(f"Reading {json_path}...")
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: {json_path} not found.")
        return

    # Initialize Pyvis Network
    # directed=True for arrows
    net = Network(height="750px", width="100%", bgcolor="#222222", font_color="white", directed=True)
    
    # Create NetworkX graph to help with layout/structure if needed, 
    # but PyVis can build directly. We'll use PyVis directly for easier styling.
    
    entities = data.get("entities", [])
    relationships = data.get("relationships", [])
    
    print(f"Adding {len(entities)} nodes...")
    for entity in entities:
        # Use name as label, ID as identifier
        # Color nodes based on some logic if needed, default is fine
        net.add_node(entity["name"], label=entity["name"], title=entity["id"], color="#97C2FC")
        
    print(f"Adding {len(relationships)} edges...")
    for rel in relationships:
        src = rel["from"]
        dst = rel["to"]
        rel_type = rel.get("type", "ownership")
        
        # Edge styling based on type
        color = "#848484" # default grey
        width = 1
        label = rel.get("percentage")
        title = f"Type: {rel_type}"
        
        if label:
            label = f"{label}%"
        else:
            label = ""
            
        dash = False
            
        if rel_type == "control":
            color = "#ff6666" # Red for control
            width = 3
            title += " (Control)"
            # No label typically for control unless specified
        elif rel_type == "trust_beneficiary":
            color = "#ffd700" # Gold
            width = 3
            dash = True # Dashed line for trust/beneficiary
            label = rel.get("label", "Beneficiary")
            
        try:
            net.add_edge(src, dst, title=title, label=str(label) if label else None, 
                         color=color, width=width, dashes=dash, arrowStrikethrough=False)
        except Exception as e:
            print(f"Warning: Could not add edge {src} -> {dst}: {e}")

    # Set physics layout options
    net.set_options("""
    var options = {
      "nodes": {
        "font": {
          "size": 16
        }
      },
      "edges": {
        "color": {
          "inherit": true
        },
        "smooth": {
          "enabled": true,
          "type": "dynamic"
        }
      },
      "physics": {
        "forceAtlas2Based": {
          "gravitationalConstant": -50,
          "centralGravity": 0.01,
          "springLength": 100,
          "springConstant": 0.08
        },
        "minVelocity": 0.75,
        "solver": "forceAtlas2Based"
      }
    }
    """)
    
    print(f"Generating {output_path}...")
    net.save_graph(output_path)
    print("Done!")
    
    # Print absolute path for user
    abs_path = os.path.abspath(output_path)
    print(f"Knowledge Graph saved to: {abs_path}")

if __name__ == "__main__":
    create_knowledge_graph()
