"""
Gradio Demo Interface

Interactive web interface for biomedical relationship extraction.
"""

import gradio as gr
import json
from src.pipeline import BioRelationshipExtractor
from src.explainer import RelationExplainer
import plotly.graph_objects as go


# Initialize pipeline globally
print("Initializing Bio Relationship Extractor...")
pipeline = None
explainer = RelationExplainer()


def init_pipeline():
    """Initialize pipeline lazily"""
    global pipeline
    if pipeline is None:
        pipeline = BioRelationshipExtractor(
            ner_model_path="./ner_biobert_final",
            re_model_path=None
        )
    return pipeline


def extract_relationships(text, confidence_threshold, max_distance):
    """
    Extract relationships from text
    
    Args:
        text: Input text
        confidence_threshold: Confidence threshold for filtering
        max_distance: Maximum distance between entities
        
    Returns:
        Tuple of (highlighted_text, entities_df, relations_df, graph, summary)
    """
    if not text.strip():
        return "Please enter some text.", None, None, None, "No text provided."
    
    try:
        # Initialize pipeline
        pipe = init_pipeline()
        
        # Extract
        result = pipe.extract_from_text(
            text,
            confidence_threshold=confidence_threshold,
            max_distance=max_distance
        )
        
        # Highlighted text
        highlighted = explainer.highlight_entities_in_text(
            text,
            result['entities']
        )
        
        # Entities table
        entities_data = []
        for ent in result['entities']:
            entities_data.append({
                "Entity": ent['text'],
                "Type": ent['type'],
                "Score": f"{ent['score']:.3f}"
            })
        
        # Relations table
        relations_data = []
        for rel in result['relationships']:
            relations_data.append({
                "Entity 1": rel['e1']['text'],
                "Relation": rel['relation'],
                "Entity 2": rel['e2']['text'],
                "Confidence": f"{rel['confidence']:.3f}"
            })
        
        # Create network graph
        graph_fig = create_network_graph(result['graph'])
        
        # Summary
        summary = result['summary']
        
        # Add explanations
        if result['relationships']:
            summary += "\n\n## Relationship Explanations\n\n"
            for i, expl in enumerate(result['explanations'][:5], 1):
                summary += f"**{i}. {expl['relation_type']}**\n"
                summary += f"{expl['explanation']}\n\n"
        
        return highlighted, entities_data, relations_data, graph_fig, summary
        
    except Exception as e:
        error_msg = f"Error during extraction: {str(e)}"
        return error_msg, None, None, None, error_msg


def create_network_graph(graph_data):
    """
    Create interactive network graph using Plotly
    
    Args:
        graph_data: Graph data with nodes and edges
        
    Returns:
        Plotly figure
    """
    nodes = graph_data.get('nodes', [])
    edges = graph_data.get('edges', [])
    
    if not nodes:
        # Return empty figure
        fig = go.Figure()
        fig.add_annotation(
            text="No relationships found",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16)
        )
        return fig
    
    # Color map for entity types
    color_map = {
        "GENE": "#90EE90",
        "MUT": "#FFB6C1",
        "DISEASE": "#FFD700",
        "DRUG": "#87CEEB",
        "PROCESS": "#DDA0DD"
    }
    
    # Create node positions (simple circular layout)
    import math
    n = len(nodes)
    positions = {}
    for i, node in enumerate(nodes):
        angle = 2 * math.pi * i / n
        x = math.cos(angle)
        y = math.sin(angle)
        positions[node['id']] = (x, y)
    
    # Create edge traces
    edge_traces = []
    for edge in edges:
        source = edge['source']
        target = edge['target']
        
        if source in positions and target in positions:
            x0, y0 = positions[source]
            x1, y1 = positions[target]
            
            edge_trace = go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode='lines',
                line=dict(width=2, color='#888'),
                hoverinfo='text',
                text=edge['relation'],
                showlegend=False
            )
            edge_traces.append(edge_trace)
    
    # Create node trace
    node_x = []
    node_y = []
    node_text = []
    node_colors = []
    
    for node in nodes:
        if node['id'] in positions:
            x, y = positions[node['id']]
            node_x.append(x)
            node_y.append(y)
            node_text.append(f"{node['id']}<br>Type: {node['type']}")
            node_colors.append(color_map.get(node['type'], '#D3D3D3'))
    
    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode='markers+text',
        text=[n['id'] for n in nodes if n['id'] in positions],
        textposition="top center",
        hovertext=node_text,
        hoverinfo='text',
        marker=dict(
            size=20,
            color=node_colors,
            line=dict(width=2, color='white')
        ),
        showlegend=False
    )
    
    # Create figure
    fig = go.Figure(data=edge_traces + [node_trace])
    
    fig.update_layout(
        title="Knowledge Graph",
        showlegend=False,
        hovermode='closest',
        margin=dict(b=0, l=0, r=0, t=40),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor='white',
        height=500
    )
    
    return fig


def export_results(text, confidence_threshold, max_distance):
    """Export results as JSON"""
    if not text.strip():
        return json.dumps({"error": "No text provided"}, indent=2)
    
    try:
        pipe = init_pipeline()
        result = pipe.extract_from_text(
            text,
            confidence_threshold=confidence_threshold,
            max_distance=max_distance
        )
        
        # Prepare exportable result
        export_data = {
            "text": result['text'],
            "entities": result['entities'],
            "relationships": result['relationships'],
            "metadata": result['metadata']
        }
        
        return json.dumps(export_data, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)}, indent=2)


# Example texts
EXAMPLES = [
    [
        "BRAF V600E mutation is associated with melanoma and can be treated with vemurafenib.",
        0.5,
        100
    ],
    [
        "TP53 mutations are commonly found in various cancers. The p53 protein plays a crucial role in cell cycle regulation and apoptosis.",
        0.5,
        100
    ],
    [
        "EGFR tyrosine kinase inhibitors such as gefitinib are used to treat non-small cell lung cancer in patients with EGFR mutations.",
        0.5,
        100
    ],
    [
        "The BCR-ABL fusion protein resulting from the Philadelphia chromosome translocation drives chronic myeloid leukemia. Imatinib targets this fusion protein.",
        0.5,
        100
    ]
]


# Create Gradio interface
def create_demo():
    """Create and launch Gradio demo"""
    
    with gr.Blocks(title="Biomedical Relationship Extractor", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # 🧬 Biomedical Relationship Extractor
            
            Extract relationships between genes, proteins, mutations, diseases, and drugs from biomedical text.
            
            **Entity Types:** GENE, MUTATION (MUT), DISEASE, DRUG, PROCESS
            
            **Relation Types:** GENE-MUTATION, MUTATION-DISEASE, GENE-DISEASE, DRUG-DISEASE, 
            GENE-PROTEIN, PROTEIN-DISEASE, DRUG-GENE, PROTEIN-PROTEIN
            """
        )
        
        with gr.Row():
            with gr.Column(scale=2):
                text_input = gr.Textbox(
                    label="Input Text",
                    placeholder="Enter biomedical text here...",
                    lines=6
                )
                
                with gr.Row():
                    confidence_slider = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.5,
                        step=0.05,
                        label="Confidence Threshold"
                    )
                    distance_slider = gr.Slider(
                        minimum=20,
                        maximum=200,
                        value=100,
                        step=10,
                        label="Max Entity Distance"
                    )
                
                with gr.Row():
                    extract_btn = gr.Button("🔬 Extract Relationships", variant="primary")
                    export_btn = gr.Button("📥 Export JSON")
            
            with gr.Column(scale=1):
                gr.Markdown("### Legend")
                gr.HTML(
                    """
                    <div style="padding: 10px;">
                        <p><span style="background-color: #90EE90; padding: 3px 8px; border-radius: 3px;">GENE</span></p>
                        <p><span style="background-color: #FFB6C1; padding: 3px 8px; border-radius: 3px;">MUTATION</span></p>
                        <p><span style="background-color: #FFD700; padding: 3px 8px; border-radius: 3px;">DISEASE</span></p>
                        <p><span style="background-color: #87CEEB; padding: 3px 8px; border-radius: 3px;">DRUG</span></p>
                        <p><span style="background-color: #DDA0DD; padding: 3px 8px; border-radius: 3px;">PROCESS</span></p>
                    </div>
                    """
                )
        
        with gr.Tabs():
            with gr.Tab("📝 Highlighted Text"):
                highlighted_output = gr.HTML(label="Entities Highlighted")
            
            with gr.Tab("📊 Entities"):
                entities_output = gr.Dataframe(
                    headers=["Entity", "Type", "Score"],
                    label="Extracted Entities"
                )
            
            with gr.Tab("🔗 Relationships"):
                relations_output = gr.Dataframe(
                    headers=["Entity 1", "Relation", "Entity 2", "Confidence"],
                    label="Extracted Relationships"
                )
            
            with gr.Tab("🕸️ Graph"):
                graph_output = gr.Plot(label="Knowledge Graph")
            
            with gr.Tab("📋 Summary"):
                summary_output = gr.Markdown(label="Analysis Summary")
            
            with gr.Tab("💾 Export"):
                json_output = gr.Code(label="JSON Export", language="json")
        
        # Connect buttons
        extract_btn.click(
            fn=extract_relationships,
            inputs=[text_input, confidence_slider, distance_slider],
            outputs=[
                highlighted_output,
                entities_output,
                relations_output,
                graph_output,
                summary_output
            ]
        )
        
        export_btn.click(
            fn=export_results,
            inputs=[text_input, confidence_slider, distance_slider],
            outputs=[json_output]
        )
        
        # Add examples
        gr.Examples(
            examples=EXAMPLES,
            inputs=[text_input, confidence_slider, distance_slider],
            outputs=[
                highlighted_output,
                entities_output,
                relations_output,
                graph_output,
                summary_output
            ],
            fn=extract_relationships,
            cache_examples=False
        )
        
        gr.Markdown(
            """
            ---
            
            **Note:** This demo uses a fine-tuned BioBERT model for entity recognition. 
            The relation extraction model can be further improved with domain-specific training data.
            
            **Powered by:** BioBERT, Transformers, Gradio, NetworkX, Plotly
            """
        )
    
    return demo


if __name__ == "__main__":
    demo = create_demo()
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860)
