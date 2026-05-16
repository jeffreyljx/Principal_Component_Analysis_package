import sys
import time
import matplotlib.pyplot as plt
from data_uploader import DataUploader #class called DataUploader
from project2pca import PCA #class called PCA with PCA operation methods

#cd "/Users/jeffrey/Desktop/Columbia Academic Content/S26/ENGI1006E/project2"
#python3 main.py abalone.csv

def main():
    # 1: read arguments from the terminal command
    if len(sys.argv) < 2: # GUARDRAIL: user must provide at least a filepath
        print("Usage: python3 main.py <filepath> [covariance|correlation]")
        return
    filepath = sys.argv[1]

    mode = "covariance"  # default PCA mode
    if len(sys.argv) >= 3:  # optional third argument: specify whether we do PCA on COV or CORR matrix
        mode = sys.argv[2].lower() #converts to lower case
        if mode not in ("covariance", "correlation"): # GUARDRAIL: only two valid modes
            print(f"Unknown mode '{mode}'. Choose 'covariance' or 'correlation'.")
            return

    # 2: load and clean the data ---
    time_load_start = time.time()

    uploader = DataUploader()
    uploader.upload(filepath)
    uploader.handle_missing()
    uploader.select_numeric()

    X = uploader.get_data()
    column_headers = uploader.get_column_headers()

    # check if all headers are numeric — means the CSV had no header row
    all_numeric_headers = True
    for header in column_headers: 
        try:
            float(header)
        except ValueError:
            all_numeric_headers = False
            break

    if all_numeric_headers: #so, if headers can be converted to floats, we need to assign names!
        print("Warning: no column names detected — using generic feature names.")
        num_features = len(column_headers)
        column_headers = []
        for feature_index in range(num_features):
            column_headers.append(f"Feature {feature_index + 1}")

    time_load_end = time.time()
    print(f"Loaded '{filepath}': {X.shape[0]} rows x {X.shape[1]} columns.")
    print(f"PCA mode: {mode}")
    print(f"Data loading and cleaning: {time_load_end - time_load_start:.4f} seconds")

    # 3: run the PCA pipeline ---
    time_pca_start = time.time()

    pca = PCA(X, column_headers)
    pca.recenter()

    if mode == "covariance":
        pca.compute_covariance()
        pca.diagonalize()
        pca.compute_trace()
        pca.compute_weights()
    else:
        pca.pca_correlation() #potential modification: separate the standardization method, call it in an if statement before running other methods. (modifies B matrix)

    pca.transform()

    time_pca_end = time.time()
    print(f"PCA computation: {time_pca_end - time_pca_start:.4f} seconds")

    # 4: print results

    # 4a: eigenvalue and variance weight for each principal component
    print("\n--- Principal Component Summary ---")
    cumulative_weight = 0.0
    for pc_index in range(pca.numcol): #iterate down eigenvalues/principal components
        cumulative_weight += pca.weights[pc_index] #add weights of each new principal component every iteration
        print(f"PC{pc_index + 1}: eigenvalue = {pca.eigenvalues[pc_index]:.4f} | " 
              f"variance explained = {pca.weights[pc_index]*100:.2f}% | " #THIS PC's individual weight as percentage
              f"cumulative = {cumulative_weight*100:.2f}%") #cum. weight as percentage

    # 4b: loadings — how much each original variable contributes to each PC: not in pca.py bcs does not set a new self.object
    print("\n--- Variable Loadings (contribution of each feature to each PC) ---")
    for pc_index in range(pca.numcol):
        print(f"\nPC{pc_index + 1}:")
        for col_index in range(pca.numcol): #goes down each Pi vector, consisting of indiv. feature contributions to variance
            print(f"  {column_headers[col_index]}: {pca.P[col_index][pc_index]:.4f}")

    # 4c: show first 5 rows of the transformed data matrix Y
    print("\n--- Transformed Data Matrix Y (first 5 rows) ---")
    for row in range(min(5, pca.numrow)):
        print(pca.Y[row])

    # --- Step 5: visualizations ---

    # shared x-axis labels for PC plots
    pc_labels = []
    for pc_index in range(pca.numcol):
        pc_labels.append(f"PC{pc_index + 1}")

    # cumulative variance line (running sum of weights as percentages)
    cumulative_weights = []
    running_total = 0.0
    for weight in pca.weights:
        running_total += weight * 100 #add weight of each PCF to running total, "like a CDF"
        cumulative_weights.append(running_total)

    # Plot 1: Scree Plot
    plt.figure(figsize=(8, 5))
    plt.bar(pc_labels, pca.weights * 100, color="cyan", label="Individual variance %")  # one bar per PC
    plt.plot(pc_labels, cumulative_weights, color="purple", marker="o", label="Cumulative variance %")  # running total line
    plt.xlabel("Principal Component")
    plt.ylabel("Variance Explained (%)")
    plt.title("Scree Plot — Variance Explained by Each Principal Component")
    plt.legend()
    plt.tight_layout() #avoids clipping/overlapping of labels
    plt.show()

    # Plot 2: Feature Loading Bar Chart for PC1
    pc1_loadings = []
    for col_index in range(pca.numcol):
        pc1_loadings.append(pca.P[col_index][0])  # column 0 of P = PC1 direction; each entry is a feature's loading

    plt.figure(figsize=(7, 5))
    plt.barh(column_headers, pc1_loadings, color="purple")  # horizontal bars, one per feature
    plt.axvline(x=0, color="black", linewidth=0.8) # reference line at 0 to show positive vs negative loadings
    plt.xlabel("Loading Value")
    plt.title("Feature Loadings for PC1")
    plt.tight_layout()
    plt.show()

    # Plot 3: 2D Projection Scatter Plot (PC1 vs PC2) --> UNCORRELATED!!!
    pc1_scores = []
    pc2_scores = []
    for row in range(pca.numrow):
        pc1_scores.append(pca.Y[row][0])  # first column of Y = scores along PC1
        pc2_scores.append(pca.Y[row][1])  # second column of Y = scores along PC2

    plt.figure(figsize=(7, 6))
    plt.scatter(pc1_scores, pc2_scores, alpha=0.5, color="purple")
    plt.xlabel(f"PC1 ({pca.weights[0] * 100:.1f}% variance explained)")
    plt.ylabel(f"PC2 ({pca.weights[1] * 100:.1f}% variance explained)")
    plt.title("2D PCA Projection — Y = BP") 
    #You can also do Y = XP, but then the means of each variable will be shifted
    plt.tight_layout()
    plt.show()

if __name__ == "__main__": #This appeared on exam2: main() will execute iff local
    main()
