import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import Rectangle, Circle
import matplotlib.gridspec as gridspec

# Set professional MIT style
plt.style.use('default')
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size': 14,
    'axes.linewidth': 1.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.major.size': 6,
    'ytick.major.size': 6,
    'xtick.minor.size': 4,
    'ytick.minor.size': 4,
    'legend.frameon': True,
    'legend.fancybox': False,
    'legend.shadow': False,
    'figure.dpi': 300
})

def create_tunneling_case_study():
    """Create a professional MIT-level tunneling case study visualization"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
    
    # Define professional purple color scheme with better contrast
    colors = {
        'curveball': '#6A4C93',      # Deep purple
        'fastball': '#9B59B6',       # Medium purple (more visible)
        'background': '#F8F6FF',     # Very light purple
        'grid': '#E0E0E0',           # Light gray
        'strike_zone': '#2C3E50',    # Dark text
        'release': '#8E44AD',        # Medium purple
        'plate': '#9B59B6'           # Purple
    }
    
    # Set background
    ax1.set_facecolor(colors['background'])
    ax2.set_facecolor(colors['background'])
    
    # Generate realistic pitch data
    np.random.seed(42)
    
    # Release point data (early similarity)
    n_pitches = 200
    
    # Curveball release points (tight cluster)
    cb_release_x = np.random.normal(-1.52, 0.08, n_pitches)
    cb_release_z = np.random.normal(6.00, 0.06, n_pitches)
    
    # Fastball release points (same cluster - deceptive)
    fb_release_x = np.random.normal(-1.52, 0.08, n_pitches)
    fb_release_z = np.random.normal(6.00, 0.06, n_pitches)
    
    # Plate location data (late divergence)
    # Curveball plate locations (low and away)
    cb_plate_x = np.random.normal(-0.3, 0.15, n_pitches)
    cb_plate_z = np.random.normal(2.1, 0.12, n_pitches)
    
    # Fastball plate locations (high and in)
    fb_plate_x = np.random.normal(0.3, 0.15, n_pitches)
    fb_plate_z = np.random.normal(3.0, 0.12, n_pitches)
    
    # Left plot: Release Point Cluster (Early Similarity)
    ax1.scatter(cb_release_x, cb_release_z, c=colors['curveball'], 
               alpha=0.8, s=120, edgecolors='white', linewidth=1, label='Curveball')
    ax1.scatter(fb_release_x, fb_release_z, c=colors['fastball'], 
               alpha=0.8, s=120, edgecolors='white', linewidth=1, label='Fastball')
    
    # Set axis properties - WIDER SCALE to show clustering better
    ax1.set_xlim(-1.8, -1.2)  # Wider range
    ax1.set_ylim(5.8, 6.2)    # Wider range
    ax1.set_xlabel('Release X (ft)', fontsize=22, fontweight='bold')
    ax1.set_ylabel('Release Z (ft)', fontsize=22, fontweight='bold')
    ax1.set_title('Release Point Cluster\n(Early Similarity)', fontsize=24, fontweight='bold', pad=20)
    ax1.grid(True, alpha=0.3, color=colors['grid'])
    ax1.legend(loc='upper left', frameon=True, fancybox=False, shadow=False, fontsize=18)
    
    # Right plot: Plate Locations (Late Divergence)
    ax2.scatter(cb_plate_x, cb_plate_z, c=colors['curveball'], 
               alpha=0.8, s=120, edgecolors='white', linewidth=1, label='Curveball')
    ax2.scatter(fb_plate_x, fb_plate_z, c=colors['fastball'], 
               alpha=0.8, s=120, edgecolors='white', linewidth=1, label='Fastball')
    
    # Add strike zone
    strike_zone = Rectangle((-0.83, 1.5), 1.66, 3.5, 
                           facecolor='none', edgecolor=colors['strike_zone'], 
                           linewidth=2, linestyle='--', alpha=0.8)
    ax2.add_patch(strike_zone)
    
    # Set axis properties
    ax2.set_xlim(-0.6, 0.6)
    ax2.set_ylim(1.8, 3.4)
    ax2.set_xlabel('Plate X (ft)', fontsize=22, fontweight='bold')
    ax2.set_ylabel('Plate Z (ft)', fontsize=22, fontweight='bold')
    ax2.set_title('Plate Locations\n(Late Divergence)', fontsize=24, fontweight='bold', pad=20)
    ax2.grid(True, alpha=0.3, color=colors['grid'])
    ax2.legend(loc='upper left', frameon=True, fancybox=False, shadow=False, fontsize=18)
    
    # Add professional styling
    for ax in [ax1, ax2]:
        ax.spines['left'].set_linewidth(2)
        ax.spines['bottom'].set_linewidth(2)
        ax.tick_params(axis='both', which='major', labelsize=16)
        ax.tick_params(axis='both', which='minor', labelsize=14)
    
    plt.tight_layout()
    return fig

if __name__ == "__main__":
    fig = create_tunneling_case_study()
    try:
        # Save to Downloads folder
        fig.savefig(r'C:\Users\dgriff06\Downloads\fig_tunneling_case_study_professional.png', 
                    dpi=300, bbox_inches='tight', facecolor='white', 
                    edgecolor='none', pad_inches=0.2)
        print("Professional Tunneling Case Study saved to Downloads folder")
    except OSError as e:
        print(f"Could not save figure: {e}")
        print("Displaying figure instead...")
    plt.show()