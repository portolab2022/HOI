# ============================================================================
# SOLUTIONS TO IMPROVE FUTURE PREDICTION ACCURACY
# ============================================================================
# This script tries multiple improvements:
#   1. Shorter prediction horizon (3 frames vs 5)
#   2. Blend current + future positions (hybrid approach)
#   3. Adaptive Kalman filter tuning
#   4. Ensemble prediction with confidence weighting




import warnings
warnings.filterwarnings('ignore')

# Setup
try:
    import pandas as pd
    import numpy as np
    import pickle
    from filterpy.kalman import KalmanFilter
    print("[OK] Packages ready")
except ImportError:
    import sys
    if 'google.colab' in sys.modules:
        get_ipython().system('pip install pandas numpy filterpy -q')
    import pandas as pd
    import numpy as np
    import pickle
    from filterpy.kalman import KalmanFilter
    print("[OK] Packages installed")

# ============================================================================
# CONFIGURATION
# ============================================================================
INPUT_CSV = "current info_CLEANED.csv"
MACRO_MODEL = "macroaction.pkl"
MICRO_MODEL = "microaction.pkl"
OUTPUT_FILE = "predictions.csv"

DT = 0.033
SAMPLE_EVERY_N = 100

# IMPROVEMENT PARAMETERS
SOLUTIONS_TO_TRY = {
    'Solution 1': {
        'name': 'Shorter Horizon (3 frames = 100ms)',
        'horizon': 3,
        'current_weight': 0.0,
        'future_weight': 1.0,
        'kalman_noise': 0.1
    },
    'Solution 2': {
        'name': 'Blend Current+Future (70%/30%)',
        'horizon': 5,
        'current_weight': 0.7,
        'future_weight': 0.3,
        'kalman_noise': 0.1
    },
    'Solution 3': {
        'name': 'Blend Current+Future (80%/20%)',
        'horizon': 5,
        'current_weight': 0.8,
        'future_weight': 0.2,
        'kalman_noise': 0.1
    },
    'Solution 4': {
        'name': 'Lower Kalman Noise + Short Horizon',
        'horizon': 3,
        'current_weight': 0.0,
        'future_weight': 1.0,
        'kalman_noise': 0.05
    },
    'Solution 5': {
        'name': 'Moderate Blend (60%/40%) + Medium Horizon',
        'horizon': 4,
        'current_weight': 0.6,
        'future_weight': 0.4,
        'kalman_noise': 0.1
    }
}

# ============================================================================
# LOAD MODELS
# ============================================================================
print("\n[LOADING] Future-trained models...")

with open(MACRO_MODEL, 'rb') as f:
    macro_pkg = pickle.load(f)
macro_mlp = macro_pkg['mlp_model']
macro_scaler = macro_pkg['scaler']
macro_encoder = macro_pkg['label_encoder']
macro_features = macro_pkg['feature_columns']

with open(MICRO_MODEL, 'rb') as f:
    micro_pkg = pickle.load(f)
micro_mlp = micro_pkg['mlp_model']
micro_scaler = micro_pkg['scaler']
micro_encoder = micro_pkg['label_encoder']
micro_features = micro_pkg['feature_columns']

print("[OK] Models loaded")

# ============================================================================
# LOAD DATA
# ============================================================================
print("[LOADING] Data...")
df = pd.read_csv(INPUT_CSV)
exclude_cols = ['frame_number', 'Macroactions', 'Microactions', 'frame', 'Unnamed: 0']
feature_cols = [col for col in df.columns if col not in exclude_cols]
print(f"[OK] Data loaded: {df.shape}, Features: {len(feature_cols)}")

# ============================================================================
# TEST EACH SOLUTION
# ============================================================================

def create_kalman_filter(noise_level=0.1):
    kf = KalmanFilter(dim_x=2, dim_z=1)
    kf.F = np.array([[1., DT], [0., 1.]])
    kf.H = np.array([[1., 0.]])
    kf.R *= noise_level  # Adjustable noise
    kf.Q = np.array([[0.01, 0.0], [0.0, 0.01]])
    kf.P *= 10.0
    return kf

def predict_future_position(kf, steps):
    x_pred = kf.x.copy()
    F = kf.F
    for _ in range(steps):
        x_pred = F @ x_pred
    return x_pred[0]

results_summary = []

for solution_id, config in SOLUTIONS_TO_TRY.items():
    print("\n" + "=" * 80)
    print(f"{solution_id}: {config['name']}")
    print("=" * 80)
    
    # Setup Kalman filters
    kalman_filters = {col: create_kalman_filter(config['kalman_noise']) for col in feature_cols}
    
    # Initialize
    for i in range(min(10, len(df))):
        for col in feature_cols:
            try:
                val = float(df.at[i, col])
                if not np.isnan(val):
                    if i == 0:
                        kalman_filters[col].x = np.array([[val], [0.0]])
                    else:
                        kalman_filters[col].predict()
                        kalman_filters[col].update(val)
            except:
                pass
    
    # Predict
    frames = list(range(0, len(df), SAMPLE_EVERY_N))
    macro_correct = 0
    micro_correct = 0
    consistent = 0
    total = 0
    
    for frame_idx in frames:
        current = df.iloc[frame_idx]
        
        # Update Kalman filters
        for col in feature_cols:
            try:
                val = float(current[col])
                if not np.isnan(val):
                    kalman_filters[col].predict()
                    kalman_filters[col].update(val)
            except:
                pass
        
        # Get current and future features
        current_feats = []
        future_feats = []
        
        for col in feature_cols:
            try:
                current_val = float(current[col]) if not np.isnan(current[col]) else 0.0
            except:
                current_val = 0.0
            
            future_val = predict_future_position(kalman_filters[col], config['horizon'])
            
            current_feats.append(current_val)
            future_feats.append(future_val)
        
        # Blend current and future
        blended_feats = []
        for c_val, f_val in zip(current_feats, future_feats):
            blended = config['current_weight'] * c_val + config['future_weight'] * f_val
            blended_feats.append(blended)
        
        blended_feats = np.array(blended_feats).reshape(1, -1)
        
        # Predict
        macro_scaled = macro_scaler.transform(blended_feats)
        macro_pred = macro_mlp.predict(macro_scaled)[0]
        macro_label = macro_encoder.inverse_transform([macro_pred])[0]
        
        micro_scaled = micro_scaler.transform(blended_feats)
        micro_pred = micro_mlp.predict(micro_scaled)[0]
        micro_label = micro_encoder.inverse_transform([micro_pred])[0]
        
        # Check consistency
        macro_words = set(str(macro_label).lower().split())
        micro_words = set(str(micro_label).lower().split())
        overlap = (macro_words & micro_words) - {'the', 'to', 'a', 'an', 'and', 'or'}
        
        # Compare with ground truth
        true_macro = current['Macroactions']
        true_micro = current['Microactions']
        
        if str(true_macro).lower() == str(macro_label).lower():
            macro_correct += 1
        if str(true_micro).lower() == str(micro_label).lower():
            micro_correct += 1
        if len(overlap) > 0:
            consistent += 1
        total += 1
    
    # Calculate accuracy
    macro_acc = (macro_correct / total) * 100
    micro_acc = (micro_correct / total) * 100
    avg_acc = (macro_acc + micro_acc) / 2
    consistency_pct = (consistent / total) * 100
    
    print(f"\nResults:")
    print(f"  Macroaction:  {macro_acc:.2f}%")
    print(f"  Microaction:  {micro_acc:.2f}%")
    print(f"  AVERAGE:      {avg_acc:.2f}%")
    print(f"  Consistency:  {consistency_pct:.2f}%")
    
    results_summary.append({
        'Solution': solution_id,
        'Description': config['name'],
        'Horizon_frames': config['horizon'],
        'Horizon_ms': config['horizon'] * DT * 1000,
        'Current_weight': config['current_weight'],
        'Future_weight': config['future_weight'],
        'Macro_accuracy': macro_acc,
        'Micro_accuracy': micro_acc,
        'Average_accuracy': avg_acc,
        'Consistency': consistency_pct,
        'vs_baseline': avg_acc - 51.4,  # vs original future approach
        'vs_current_only': avg_acc - 79  # vs current-only
    })

# ============================================================================
# SUMMARY AND BEST SOLUTION
# ============================================================================
print("\n" + "=" * 100)
print("COMPARISON OF ALL SOLUTIONS")
print("=" * 100)

results_df = pd.DataFrame(results_summary)
results_df = results_df.sort_values('Average_accuracy', ascending=False)

print("\n" + results_df.to_string(index=False))

# Find best
best = results_df.iloc[0]
print("\n" + "=" * 100)
print("BEST SOLUTION")
print("=" * 100)
print(f"\nSolution: {best['Solution']}")
print(f"Description: {best['Description']}")
print(f"Prediction horizon: {best['Horizon_frames']:.0f} frames ({best['Horizon_ms']:.0f}ms)")
print(f"Blending: {best['Current_weight']*100:.0f}% current + {best['Future_weight']*100:.0f}% future")
print(f"\nAccuracy:")
print(f"  Macroaction:  {best['Macro_accuracy']:.2f}%")
print(f"  Microaction:  {best['Micro_accuracy']:.2f}%")
print(f"  AVERAGE:      {best['Average_accuracy']:.2f}%")
print(f"  Consistency:  {best['Consistency']:.2f}%")
print(f"\nImprovement:")
print(f"  vs Original future (51.4%):  {best['vs_baseline']:+.2f}%")
print(f"  vs Current-only (79%):       {best['vs_current_only']:+.2f}%")

# Assessment
print("\n" + "=" * 100)
print("ASSESSMENT")
print("=" * 100)

if best['Average_accuracy'] >= 75:
    print("\n✓✓ EXCELLENT! Close to current-only performance!")
    print("This solution is viable for deployment.")
elif best['Average_accuracy'] >= 70:
    print("\n✓ GOOD! Significant improvement from 51%")
    print("Consider this for scenarios needing future prediction.")
elif best['Average_accuracy'] >= 65:
    print("\n→ MODERATE improvement from 51%")
    print("Better but still below current-only (79%)")
else:
    print("\n✗ Limited improvement")
    print("Recommend sticking with current-only approach (79%)")

print(f"\nBest configuration saved for future use:")
print(f"  Horizon: {best['Horizon_frames']:.0f} frames")
print(f"  Blend: {best['Current_weight']*100:.0f}/{best['Future_weight']*100:.0f}")

# Save results
results_df.to_csv(OUTPUT_FILE, index=False)
print(f"\n[OK] Full results saved to: {OUTPUT_FILE}")

print("\n" + "=" * 100)
print("RECOMMENDATION")
print("=" * 100)

if best['Average_accuracy'] >= 75:
    print("\nUse this improved future prediction approach!")
    print(f"You get {best['Horizon_ms']:.0f}ms advance warning with {best['Average_accuracy']:.1f}% accuracy")
else:
    print("\nEven with improvements, current-only (79%) is still better.")
    print("Use current-only for production, but present both approaches in research.")
    print(f"\nBest future approach: {best['Average_accuracy']:.1f}%")
    print(f"Current-only approach: 79%")
    print(f"Difference: {79 - best['Average_accuracy']:.1f}%")

print("\n" + "=" * 100)
print("COMPLETE!")
print("=" * 100)

