#!/usr/bin/env python3
"""
Gradio Web Interface for Biomedical Relationship Extraction
"""

import gradio as gr
import json
from src.pipeline import BioRelationshipExtractor
import plotly.graph_objects as go
import networkx as nx

# Initialize extractor (will use rule-based RE if model not available)
print("Initializing Biomedical Relationship Extractor...")
extractor = BioRelationshipExtractor(ner_model_path="./ner_biobert_final")
print("Ready!")


def create_entity_html(text, entities):
    """Create HTML with highlighted entities"""
    if not entities:
        return f'<div style="line-height: 2.5; font-size: 16px;">{text}</div>'
    
    # Sort entities by start position
    entities_sorted = sorted(entities, key=lambda x: x['start'])
    
    html = ""
    last_end = 0
    
    color_map = {
        'GENE': '#FF6B6B',
        'MUT': '#4ECDC4',
        'DISEASE': '#FFE66D',
        'DRUG': '#95E1D3',
        'PROCESS': '#C7CEEA'
    }
    
    for entity in entities_sorted:
        # Add text before entity
        html += text[last_end:entity['start']]
        
        # Add highlighted entity
        color = color_map.get(entity['type'], '#CCCCCC')
        html += f'<mark style="background-color: {color}; padding: 2px 4px; border-radius: 3px; font-weight: bold;" title="{entity["type"]}">{entity["text"]}</mark>'
        
        last_end = entity['end']
    
    # Add remaining text
    html += text[last_end:]
    
    return f'<div style="line-height: 2.5; font-size: 16px;">{html}</div>'


def create_network_graph(graph_data):
    """Create interactive network visualization using Plotly"""
    nodes = graph_data.get('nodes', [])
    edges = graph_data.get('edges', [])
    
    if not nodes:
        # Return empty figure with message
        fig = go.Figure()
        fig.add_annotation(
            text="No entities found to visualize",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20)
        )
        fig.update_layout(
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor='white',
            height=600
        )
        return fig
    
    # Create node positions using networkx layout
    G = nx.Graph()
    for node in nodes:
        G.add_node(node['id'])
    for edge in edges:
        G.add_edge(edge['source'], edge['target'])
    
    # Use spring layout for positioning
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    
    # Create edge traces
    edge_traces = []
    for edge in edges:
        if edge['source'] in pos and edge['target'] in pos:
            x0, y0 = pos[edge['source']]
            x1, y1 = pos[edge['target']]
            
            edge_trace = go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode='lines',
                line=dict(width=2, color='#888'),
                hoverinfo='text',
                text=f"{edge['relation']} (confidence: {edge['confidence']:.2%})",
                showlegend=False
            )
            edge_traces.append(edge_trace)
    
    # Create node trace
    node_x = []
    node_y = []
    node_text = []
    node_colors = []
    node_hover = []
    
    for node in nodes:
        if node['id'] in pos:
            x, y = pos[node['id']]
            node_x.append(x)
            node_y.append(y)
            node_text.append(node['label'])
            node_colors.append(node['color'])
            node_hover.append(f"{node['label']} ({node['type']})")
    
    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode='markers+text',
        marker=dict(
            size=30,
            color=node_colors,
            line=dict(width=2, color='white')
        ),
        text=node_text,
        textposition='top center',
        textfont=dict(size=12, color='black', family='Arial Black'),
        hoverinfo='text',
        hovertext=node_hover,
        showlegend=False
    )
    
    # Create figure
    fig = go.Figure(data=edge_traces + [node_trace])
    fig.update_layout(
        title="Knowledge Graph Visualization",
        showlegend=False,
        hovermode='closest',
        margin=dict(b=20, l=5, r=5, t=40),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor='white',
        height=600
    )
    
    return fig


def create_relationship_table(relationships):
    """Create formatted table of relationships"""
    if not relationships:
        return []
    
    table_data = []
    for rel in relationships:
        table_data.append([
            rel['entity1']['text'],
            rel['relation'],
            rel['entity2']['text'],
            f"{rel['confidence']:.2%}"
        ])
    
    return table_data


def process_text(text):
    """Main processing function"""
    if not text or not text.strip():
        return (
            "<p>Please enter some text.</p>",
            go.Figure(),
            [],
            {}
        )
    
    try:
        # Extract relationships
        results = extractor.extract_from_text(text)
        
        # Create visualizations
        entity_html = create_entity_html(text, results['entities'])
        graph_fig = create_network_graph(results['graph'])
        relationship_table = create_relationship_table(results['relationships'])
        
        return entity_html, graph_fig, relationship_table, results
    
    except Exception as e:
        error_msg = f"<p style='color: red;'>Error processing text: {str(e)}</p>"
        return error_msg, go.Figure(), [], {"error": str(e)}


# Example texts
examples = [
    "The BRAF V600E mutation is frequently observed in melanoma patients and can be targeted by vemurafenib treatment.",
    "TP53 gene mutations are associated with increased risk of breast cancer and ovarian cancer.",
    "Imatinib targets the BCR-ABL fusion protein in chronic myeloid leukemia patients.",
    "EGFR mutations in non-small cell lung cancer respond well to gefitinib and erlotinib therapy.",
    "The JAK2 V617F mutation is a driver mutation in myeloproliferative neoplasms."
]

# Create Gradio interface
with gr.Blocks(theme=gr.themes.Soft(), title="Biomedical Relationship Extractor") as demo:
    gr.Markdown("""
    # 🧬 Genetic–Protein–Disease Relationship Extractor
    
    **Extract and visualize relationships between genes, proteins, mutations, diseases, and drugs from biomedical text.**
    
    This system uses fine-tuned BioBERT models for Named Entity Recognition and Relation Extraction.
    
    ### Entity Types:
    - 🧬 **GENE** - Gene names
    - 🔬 **MUT** - Genetic mutations  
    - 🏥 **DISEASE** - Disease names
    - 💊 **DRUG** - Drug/treatment names
    - ⚙️ **PROCESS** - Biological processes
    """)
    
    with gr.Row():
        with gr.Column(scale=2):
            input_text = gr.Textbox(
                label="Enter Research Text",
                placeholder="Paste a sentence or paragraph from a biomedical research paper...",
                lines=6
            )
            
            with gr.Row():
                submit_btn = gr.Button("🔍 Extract Relationships", variant="primary", size="lg")
                clear_btn = gr.ClearButton([input_text], value="Clear")
            
            gr.Examples(
                examples=examples,
                inputs=input_text,
                label="Example Texts"
            )
    
    gr.Markdown("## 📊 Results")
    
    with gr.Tab("🎯 Highlighted Entities"):
        entity_output = gr.HTML(label="Entities")
        
        gr.Markdown("""
        **Legend:**
        - <mark style="background-color: #FF6B6B; padding: 2px 6px;">GENE</mark>
        - <mark style="background-color: #4ECDC4; padding: 2px 6px;">MUT</mark>
        - <mark style="background-color: #FFE66D; padding: 2px 6px;">DISEASE</mark>
        - <mark style="background-color: #95E1D3; padding: 2px 6px;">DRUG</mark>
        - <mark style="background-color: #C7CEEA; padding: 2px 6px;">PROCESS</mark>
        """)
    
    with gr.Tab("🕸️ Knowledge Graph"):
        graph_output = gr.Plot(label="Interactive Network Graph")
    
    with gr.Tab("📋 Relationships Table"):
        table_output = gr.Dataframe(
            headers=["Entity 1", "Relation", "Entity 2", "Confidence"],
            label="Extracted Relationships",
            interactive=False
        )
    
    with gr.Tab("💾 JSON Export"):
        json_output = gr.JSON(label="Complete Results")
    
    # Connect the interface
    submit_btn.click(
        fn=process_text,
        inputs=input_text,
        outputs=[entity_output, graph_output, table_output, json_output]
    )
    
    gr.Markdown("""
    ---
    ### 🔬 About This Tool
    
    This extractor uses:
    - **NER Model:** Fine-tuned BioBERT on biomedical entities
    - **RE Model:** Relation extraction between entity pairs (rule-based or ML)
    - **Knowledge Graph:** NetworkX-based graph representation
    - **Visualization:** Interactive Plotly network graphs
    
    **Developed by:** gaur-avvv | **Model:** BioBERT (dmis-lab/biobert-base-cased-v1.1)
    """)


if __name__ == "__main__":
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860)
