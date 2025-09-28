import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from matplotlib.patches import Rectangle, FancyBboxPatch
import matplotlib.patches as mpatches

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def create_3d_siamese_architecture():
    """Create a professional 3D visualization of the Siamese Neural Network architecture"""
    
    fig = plt.figure(figsize=(16, 12))
    ax = fig.add_subplot(111, projection='3d')
    
    # Define colors
    colors = {
        'input': '#FF6B6B',      # Red
        'encoder': '#4ECDC4',    # Teal
        'projection': '#45B7D1', # Blue
        'loss': '#96CEB4',       # Green
        'connection': '#FFEAA7', # Yellow
        'embedding': '#DDA0DD'   # Plum
    }
    
    # Input Layer (3D boxes)
    input_y = 0
    input_x1, input_x2 = -3, 3
    input_z = 0
    
    # Create input boxes
    ax.bar3d(input_x1-0.5, input_y-0.3, input_z-0.3, 1, 0.6, 0.6, 
             color=colors['input'], alpha=0.8, edgecolor='black', linewidth=2)
    ax.bar3d(input_x2-0.5, input_y-0.3, input_z-0.3, 1, 0.6, 0.6, 
             color=colors['input'], alpha=0.8, edgecolor='black', linewidth=2)
    
    # Encoder Layers (3D stacked boxes)
    encoder_layers = [
        {'pos': (-2, 0, 0), 'size': (0.8, 0.4, 0.4), 'label': 'Dense\n256'},
        {'pos': (-2, 0, 0.6), 'size': (0.8, 0.4, 0.4), 'label': 'Dense\n128'},
        {'pos': (-2, 0, 1.2), 'size': (0.8, 0.4, 0.4), 'label': 'Dense\n64'},
        {'pos': (-2, 0, 1.8), 'size': (0.8, 0.4, 0.4), 'label': 'Embed\n32D'},
    ]
    
    encoder_layers2 = [
        {'pos': (2, 0, 0), 'size': (0.8, 0.4, 0.4), 'label': 'Dense\n256'},
        {'pos': (2, 0, 0.6), 'size': (0.8, 0.4, 0.4), 'label': 'Dense\n128'},
        {'pos': (2, 0, 1.2), 'size': (0.8, 0.4, 0.4), 'label': 'Dense\n64'},
        {'pos': (2, 0, 1.8), 'size': (0.8, 0.4, 0.4), 'label': 'Embed\n32D'},
    ]
    
    # Draw encoder layers
    for layer in encoder_layers:
        x, y, z = layer['pos']
        dx, dy, dz = layer['size']
        ax.bar3d(x-dx/2, y-dy/2, z-dz/2, dx, dy, dz, 
                color=colors['encoder'], alpha=0.7, edgecolor='black', linewidth=1)
        ax.text(x, y, z+0.3, layer['label'], ha='center', va='center', fontsize=8, fontweight='bold')
    
    for layer in encoder_layers2:
        x, y, z = layer['pos']
        dx, dy, dz = layer['size']
        ax.bar3d(x-dx/2, y-dy/2, z-dz/2, dx, dy, dz, 
                color=colors['encoder'], alpha=0.7, edgecolor='black', linewidth=1)
        ax.text(x, y, z+0.3, layer['label'], ha='center', va='center', fontsize=8, fontweight='bold')
    
    # Projection Head (3D box)
    proj_x, proj_y, proj_z = 0, 0, 2.5
    proj_dx, proj_dy, proj_dz = 1.5, 0.6, 0.6
    ax.bar3d(proj_x-proj_dx/2, proj_y-proj_dy/2, proj_z-proj_dz/2, 
            proj_dx, proj_dy, proj_dz, 
            color=colors['projection'], alpha=0.8, edgecolor='black', linewidth=2)
    ax.text(proj_x, proj_y, proj_z+0.4, 'Projection Head\nL2 Normalization', 
           ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Contrastive Loss (3D sphere)
    loss_x, loss_y, loss_z = 0, 0, 3.8
    ax.scatter([loss_x], [loss_y], [loss_z], s=1000, c=colors['loss'], 
              alpha=0.8, edgecolor='black', linewidth=2)
    ax.text(loss_x, loss_y, loss_z+0.3, 'InfoNCE Loss\nτ = 0.07', 
           ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Connections (3D lines)
    # Input to Encoder connections
    ax.plot([input_x1, -2], [input_y, 0], [input_z, 0], 
           color=colors['connection'], linewidth=3, alpha=0.7)
    ax.plot([input_x2, 2], [input_y, 0], [input_z, 0], 
           color=colors['connection'], linewidth=3, alpha=0.7)
    
    # Encoder to Projection connections
    ax.plot([-2, 0], [0, 0], [1.8, 2.2], 
           color=colors['connection'], linewidth=3, alpha=0.7)
    ax.plot([2, 0], [0, 0], [1.8, 2.2], 
           color=colors['connection'], linewidth=3, alpha=0.7)
    
    # Projection to Loss connection
    ax.plot([0, 0], [0, 0], [2.8, 3.5], 
           color=colors['connection'], linewidth=3, alpha=0.7)
    
    # Add embedding space visualization
    np.random.seed(42)
    n_points = 50
    embed_points_x = np.random.normal(0, 0.2, n_points)
    embed_points_y = np.random.normal(0, 0.2, n_points)
    embed_points_z = np.random.normal(2.2, 0.2, n_points)
    
    ax.scatter(embed_points_x, embed_points_y, embed_points_z, 
              s=20, c=colors['embedding'], alpha=0.6)
    
    # Add labels
    ax.text(input_x1, input_y-0.8, input_z, 'Pitch 1\n(27 features)', 
           ha='center', va='center', fontsize=9, fontweight='bold')
    ax.text(input_x2, input_y-0.8, input_z, 'Pitch 2\n(27 features)', 
           ha='center', va='center', fontsize=9, fontweight='bold')
    
    ax.text(-2, -0.8, 0.9, 'Shared Encoder\nBranch 1', 
           ha='center', va='center', fontsize=9, fontweight='bold')
    ax.text(2, -0.8, 0.9, 'Shared Encoder\nBranch 2', 
           ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Set axis properties
    ax.set_xlim(-4, 4)
    ax.set_ylim(-2, 2)
    ax.set_zlim(-0.5, 4.5)
    
    ax.set_xlabel('Network Width', fontsize=12, fontweight='bold')
    ax.set_ylabel('Depth', fontsize=12, fontweight='bold')
    ax.set_zlabel('Processing Flow', fontsize=12, fontweight='bold')
    
    # Add title
    ax.text2D(0.5, 0.95, 'Siamese Neural Network Architecture for Pitch Deception Detection', 
             transform=ax.transAxes, fontsize=16, fontweight='bold', ha='center')
    
    # Add subtitle
    ax.text2D(0.5, 0.90, '3D Visualization: How PDI Learns Deception Patterns', 
             transform=ax.transAxes, fontsize=12, ha='center', style='italic')
    
    # Add legend
    legend_elements = [
        mpatches.Patch(color=colors['input'], label='Input Features (27D)'),
        mpatches.Patch(color=colors['encoder'], label='Shared Encoder Layers'),
        mpatches.Patch(color=colors['projection'], label='Projection Head'),
        mpatches.Patch(color=colors['loss'], label='Contrastive Loss'),
        mpatches.Patch(color=colors['embedding'], label='Embedding Space'),
        mpatches.Patch(color=colors['connection'], label='Data Flow')
    ]
    
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0.02, 0.98))
    
    # Add technical details box
    tech_text = """Key Architecture Features:
• Shared Weights: Both branches use identical parameters
• Contrastive Learning: InfoNCE loss separates deceptive/non-deceptive pairs
• Embedding Space: 32D representations on unit sphere
• Feature Fusion: Raw kinematics + engineered tunnel features
• Projection Head: 2-layer MLP with LayerNorm and Dropout"""
    
    ax.text2D(0.02, 0.02, tech_text, transform=ax.transAxes, 
             fontsize=9, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))
    
    # Set viewing angle for best perspective
    ax.view_init(elev=20, azim=45)
    
    plt.tight_layout()
    return fig

def create_contrastive_learning_flow():
    """Create a 2D flow diagram showing contrastive learning process"""
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Define positions
    positions = {
        'input1': (1, 6),
        'input2': (1, 2),
        'encoder1': (3, 6),
        'encoder2': (3, 2),
        'embed1': (5, 6),
        'embed2': (5, 2),
        'similar': (7, 5),
        'dissimilar': (7, 3),
        'loss': (9, 4)
    }
    
    # Draw components
    components = {
        'input1': {'pos': positions['input1'], 'size': (1, 1), 'color': '#FF6B6B', 'label': 'Pitch 1\n(Deceptive Pair)'},
        'input2': {'pos': positions['input2'], 'size': (1, 1), 'color': '#FF6B6B', 'label': 'Pitch 2\n(Deceptive Pair)'},
        'encoder1': {'pos': positions['encoder1'], 'size': (1.2, 1), 'color': '#4ECDC4', 'label': 'Encoder\nBranch 1'},
        'encoder2': {'pos': positions['encoder2'], 'size': (1.2, 1), 'color': '#4ECDC4', 'label': 'Encoder\nBranch 2'},
        'embed1': {'pos': positions['embed1'], 'size': (1, 1), 'color': '#DDA0DD', 'label': 'Embedding 1\n(32D)'},
        'embed2': {'pos': positions['embed2'], 'size': (1, 1), 'color': '#DDA0DD', 'label': 'Embedding 2\n(32D)'},
        'similar': {'pos': positions['similar'], 'size': (1, 0.8), 'color': '#96CEB4', 'label': 'Similar\n(Close)'},
        'dissimilar': {'pos': positions['dissimilar'], 'size': (1, 0.8), 'color': '#FFB347', 'label': 'Dissimilar\n(Far)'},
        'loss': {'pos': positions['loss'], 'size': (1.5, 1), 'color': '#FF6B9D', 'label': 'InfoNCE Loss\nMinimize Distance'}
    }
    
    # Draw boxes
    for name, comp in components.items():
        x, y = comp['pos']
        w, h = comp['size']
        rect = Rectangle((x-w/2, y-h/2), w, h, 
                        facecolor=comp['color'], alpha=0.8, 
                        edgecolor='black', linewidth=2)
        ax.add_patch(rect)
        ax.text(x, y, comp['label'], ha='center', va='center', 
               fontsize=9, fontweight='bold')
    
    # Draw arrows
    arrows = [
        (positions['input1'], positions['encoder1'], 'Features'),
        (positions['input2'], positions['encoder2'], 'Features'),
        (positions['encoder1'], positions['embed1'], 'Encoding'),
        (positions['encoder2'], positions['embed2'], 'Encoding'),
        (positions['embed1'], positions['similar'], 'Distance'),
        (positions['embed2'], positions['similar'], 'Distance'),
        (positions['similar'], positions['loss'], 'Minimize'),
        (positions['dissimilar'], positions['loss'], 'Maximize')
    ]
    
    for start, end, label in arrows:
        ax.annotate('', xy=end, xytext=start,
                   arrowprops=dict(arrowstyle='->', lw=2, color='darkblue'))
        mid_x = (start[0] + end[0]) / 2
        mid_y = (start[1] + end[1]) / 2
        ax.text(mid_x, mid_y+0.2, label, ha='center', va='center', 
               fontsize=8, style='italic')
    
    # Add title and labels
    ax.set_title('Contrastive Learning Process: How PDI Learns Deception', 
                fontsize=16, fontweight='bold', pad=20)
    
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # Add explanation text
    explanation = """The Siamese network learns by:
1. Processing pitch pairs through identical encoders
2. Creating embeddings in shared 32D space
3. Minimizing distance between deceptive pairs
4. Maximizing distance between non-deceptive pairs
5. Using InfoNCE loss to optimize the embedding space"""
    
    ax.text(0.5, 0.5, explanation, transform=ax.transAxes, 
           fontsize=10, bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
    
    plt.tight_layout()
    return fig

if __name__ == "__main__":
    # Create 3D architecture visualization
    fig1 = create_3d_siamese_architecture()
    fig1.savefig('reports/figures/fig_siamese_3d_architecture.png', 
                 dpi=300, bbox_inches='tight', facecolor='white')
    print("3D Siamese Architecture saved to reports/figures/fig_siamese_3d_architecture.png")
    
    # Create contrastive learning flow
    fig2 = create_contrastive_learning_flow()
    fig2.savefig('reports/figures/fig_contrastive_learning_flow.png', 
                 dpi=300, bbox_inches='tight', facecolor='white')
    print("Contrastive Learning Flow saved to reports/figures/fig_contrastive_learning_flow.png")
    
    plt.show()