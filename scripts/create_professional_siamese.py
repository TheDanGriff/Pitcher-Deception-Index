import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Arrow
import numpy as np
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.gridspec as gridspec

# Set professional style
plt.style.use('default')
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size': 12,
    'axes.linewidth': 1.2,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.major.size': 5,
    'ytick.major.size': 5,
    'xtick.minor.size': 3,
    'ytick.minor.size': 3,
    'legend.frameon': True,
    'legend.fancybox': False,
    'legend.shadow': False,
    'figure.dpi': 300
})

def create_professional_siamese_architecture():
    """Create a MIT-level professional Siamese NN architecture diagram"""
    
    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.3)
    
    # Main architecture diagram
    ax_main = fig.add_subplot(gs[0])
    
    # Define professional color scheme
    colors = {
        'input': '#2E86AB',      # Professional blue
        'encoder': '#A23B72',    # Deep magenta
        'projection': '#F18F01', # Orange
        'loss': '#C73E1D',      # Red
        'connection': '#6C757D', # Gray
        'text': '#212529',      # Dark gray
        'background': '#F8F9FA'  # Light gray
    }
    
    # Set background
    ax_main.set_facecolor(colors['background'])
    
    # Define layer positions and sizes
    layer_width = 1.2
    layer_height = 0.8
    layer_spacing = 2.0
    branch_spacing = 3.0
    
    # Input layers
    input1_x, input1_y = 0, 4
    input2_x, input2_y = 0, 2
    
    # Encoder layers (Branch 1)
    enc1_layers = [
        {'x': input1_x + layer_spacing, 'y': input1_y, 'label': 'Dense\n256', 'color': colors['encoder']},
        {'x': input1_x + 2*layer_spacing, 'y': input1_y, 'label': 'Dense\n128', 'color': colors['encoder']},
        {'x': input1_x + 3*layer_spacing, 'y': input1_y, 'label': 'Dense\n64', 'color': colors['encoder']},
        {'x': input1_x + 4*layer_spacing, 'y': input1_y, 'label': 'Embed\n32D', 'color': colors['encoder']}
    ]
    
    # Encoder layers (Branch 2)
    enc2_layers = [
        {'x': input2_x + layer_spacing, 'y': input2_y, 'label': 'Dense\n256', 'color': colors['encoder']},
        {'x': input2_x + 2*layer_spacing, 'y': input2_y, 'label': 'Dense\n128', 'color': colors['encoder']},
        {'x': input2_x + 3*layer_spacing, 'y': input2_y, 'label': 'Dense\n64', 'color': colors['encoder']},
        {'x': input2_x + 4*layer_spacing, 'y': input2_y, 'label': 'Embed\n32D', 'color': colors['encoder']}
    ]
    
    # Projection head
    proj_x, proj_y = 6*layer_spacing, 3
    
    # Loss function
    loss_x, loss_y = 8*layer_spacing, 3
    
    # Draw input layers
    input1_box = FancyBboxPatch((input1_x - layer_width/2, input1_y - layer_height/2), 
                               layer_width, layer_height,
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['input'], 
                               edgecolor='black', linewidth=1.5)
    ax_main.add_patch(input1_box)
    ax_main.text(input1_x, input1_y, 'Pitch 1\n(27 features)', 
                ha='center', va='center', fontsize=10, fontweight='bold', color='white')
    
    input2_box = FancyBboxPatch((input2_x - layer_width/2, input2_y - layer_height/2), 
                               layer_width, layer_height,
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['input'], 
                               edgecolor='black', linewidth=1.5)
    ax_main.add_patch(input2_box)
    ax_main.text(input2_x, input2_y, 'Pitch 2\n(27 features)', 
                ha='center', va='center', fontsize=10, fontweight='bold', color='white')
    
    # Draw encoder layers
    for layer in enc1_layers:
        box = FancyBboxPatch((layer['x'] - layer_width/2, layer['y'] - layer_height/2), 
                           layer_width, layer_height,
                           boxstyle="round,pad=0.1", 
                           facecolor=layer['color'], 
                           edgecolor='black', linewidth=1.2)
        ax_main.add_patch(box)
        ax_main.text(layer['x'], layer['y'], layer['label'], 
                    ha='center', va='center', fontsize=9, fontweight='bold', color='white')
    
    for layer in enc2_layers:
        box = FancyBboxPatch((layer['x'] - layer_width/2, layer['y'] - layer_height/2), 
                           layer_width, layer_height,
                           boxstyle="round,pad=0.1", 
                           facecolor=layer['color'], 
                           edgecolor='black', linewidth=1.2)
        ax_main.add_patch(box)
        ax_main.text(layer['x'], layer['y'], layer['label'], 
                    ha='center', va='center', fontsize=9, fontweight='bold', color='white')
    
    # Draw projection head
    proj_box = FancyBboxPatch((proj_x - layer_width, proj_y - layer_height/2), 
                             layer_width*2, layer_height,
                             boxstyle="round,pad=0.1", 
                             facecolor=colors['projection'], 
                             edgecolor='black', linewidth=1.5)
    ax_main.add_patch(proj_box)
    ax_main.text(proj_x, proj_y, 'Projection Head\nL2 Normalization', 
                ha='center', va='center', fontsize=10, fontweight='bold', color='white')
    
    # Draw loss function
    loss_circle = Circle((loss_x, loss_y), 0.6, 
                        facecolor=colors['loss'], 
                        edgecolor='black', linewidth=1.5)
    ax_main.add_patch(loss_circle)
    ax_main.text(loss_x, loss_y, 'InfoNCE\nLoss', 
                ha='center', va='center', fontsize=10, fontweight='bold', color='white')
    
    # Draw connections
    connection_props = dict(arrowstyle='->', lw=2, color=colors['connection'], alpha=0.8)
    
    # Input to first encoder
    ax_main.annotate('', xy=(input1_x + layer_spacing - layer_width/2, input1_y), 
                    xytext=(input1_x + layer_width/2, input1_y), arrowprops=connection_props)
    ax_main.annotate('', xy=(input2_x + layer_spacing - layer_width/2, input2_y), 
                    xytext=(input2_x + layer_width/2, input2_y), arrowprops=connection_props)
    
    # Encoder connections
    for i in range(len(enc1_layers) - 1):
        ax_main.annotate('', xy=(enc1_layers[i+1]['x'] - layer_width/2, enc1_layers[i+1]['y']), 
                        xytext=(enc1_layers[i]['x'] + layer_width/2, enc1_layers[i]['y']), 
                        arrowprops=connection_props)
        ax_main.annotate('', xy=(enc2_layers[i+1]['x'] - layer_width/2, enc2_layers[i+1]['y']), 
                        xytext=(enc2_layers[i]['x'] + layer_width/2, enc2_layers[i]['y']), 
                        arrowprops=connection_props)
    
    # Encoder to projection
    ax_main.annotate('', xy=(proj_x - layer_width, proj_y + 0.2), 
                    xytext=(enc1_layers[-1]['x'] + layer_width/2, enc1_layers[-1]['y']), 
                    arrowprops=connection_props)
    ax_main.annotate('', xy=(proj_x - layer_width, proj_y - 0.2), 
                    xytext=(enc2_layers[-1]['x'] + layer_width/2, enc2_layers[-1]['y']), 
                    arrowprops=connection_props)
    
    # Projection to loss
    ax_main.annotate('', xy=(loss_x - 0.6, loss_y), 
                    xytext=(proj_x + layer_width, proj_y), 
                    arrowprops=connection_props)
    
    # Add weight sharing indicator
    ax_main.plot([enc1_layers[0]['x'], enc2_layers[0]['x']], 
                [enc1_layers[0]['y'] + layer_height/2 + 0.2, enc2_layers[0]['y'] - layer_height/2 - 0.2], 
                'k--', linewidth=2, alpha=0.6)
    ax_main.text((enc1_layers[0]['x'] + enc2_layers[0]['x'])/2, 
                (enc1_layers[0]['y'] + enc2_layers[0]['y'])/2 + 0.3, 
                'Shared Weights', ha='center', va='center', 
                fontsize=9, style='italic', color=colors['text'])
    
    # Add mathematical notation
    ax_main.text(proj_x, proj_y + 1.2, r'$z_i = \text{L2Norm}(f_\theta(x_i))$', 
                ha='center', va='center', fontsize=12, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.9))
    
    ax_main.text(loss_x, loss_y + 1.2, r'$\mathcal{L} = -\log \frac{\exp(z_i^T z_j / \tau)}{\sum_{k \neq i} \exp(z_i^T z_k / \tau)}$', 
                ha='center', va='center', fontsize=10, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.9))
    
    # Set axis properties
    ax_main.set_xlim(-1, 10)
    ax_main.set_ylim(0.5, 5.5)
    ax_main.set_aspect('equal')
    ax_main.axis('off')
    
    # Add title
    ax_main.text(4.5, 5.2, 'Siamese Neural Network Architecture for Pitch Deception Detection', 
                ha='center', va='center', fontsize=16, fontweight='bold', color=colors['text'])
    
    # Add technical details panel
    ax_details = fig.add_subplot(gs[1])
    ax_details.set_facecolor(colors['background'])
    ax_details.axis('off')
    
    # Technical specifications
    tech_specs = [
        "• Input Features: 27D (14 kinematic + 13 engineered tunnel features)",
        "• Encoder Architecture: 3-layer MLP (256→128→64→32) with ReLU activation and Dropout",
        "• Weight Sharing: Identical parameters across both encoder branches",
        "• Projection Head: 2-layer MLP with LayerNorm and L2 normalization",
        "• Loss Function: InfoNCE with temperature τ = 0.07",
        "• Training: AdamW optimizer (lr=3e-4, wd=1e-4) with early stopping",
        "• Validation: Pitcher-disjoint splits to prevent overfitting"
    ]
    
    for i, spec in enumerate(tech_specs):
        ax_details.text(0.02, 0.9 - i*0.12, spec, transform=ax_details.transAxes, 
                       fontsize=10, color=colors['text'], fontweight='normal')
    
    # Add performance metrics
    ax_details.text(0.5, 0.9, "Model Performance:", transform=ax_details.transAxes, 
                   fontsize=12, fontweight='bold', color=colors['text'])
    
    metrics = [
        "ROC-AUC: 0.9854 | PR-AUC: 0.9421 | Recall@1: 98.4% | MAP@10: 0.8912"
    ]
    
    for i, metric in enumerate(metrics):
        ax_details.text(0.5, 0.7 - i*0.1, metric, transform=ax_details.transAxes, 
                       fontsize=10, color=colors['text'], ha='center')
    
    plt.tight_layout()
    return fig

if __name__ == "__main__":
    fig = create_professional_siamese_architecture()
    fig.savefig('reports/figures/fig_siamese_architecture_professional.png', 
                dpi=300, bbox_inches='tight', facecolor='white', 
                edgecolor='none', pad_inches=0.1)
    print("Professional Siamese Architecture saved to reports/figures/fig_siamese_architecture_professional.png")
    plt.show()
