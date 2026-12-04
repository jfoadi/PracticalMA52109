## Statement of integrity and use of generative AI

I used Claude (Anthropic) throughout, as follows:

**Task 1:** I ran the tests, read the failures and fixed the failures. Claude confirmed my fixes were correct.

**Task 2:** Claude identified the bugs in the demo script; I applied fixes to them, ran the script, checked the output plot, and wrote EXPLANATION.md.

**Task 3:** Claude drafted "interactive_demo.py". I read through the
code, ran it several times with different and invalid inputs, and checked the plots.

**Task 4:** Claude drafted "cluster_experiment.py". I suggested extending the dispersion range and separating the separated and overlapping regimes, which Claude implemented. I ran the experiment, checked the plots and numbers, and adapted the discussion in EXPLANATION.md.

**Task 5:** Claude analysed the datasets and drafted the new functions in "algorithms.py" and "cluster_difficult.py". I integrated them into the package, fixed an installation issue, ran the tests and demo, and checked the outputs. I then used Claude to generate "data/rogue_data.csv" so that I could test the robustness of this package and come to a conclusion - found at the end of this file.

I have reviewed all of the submitted code and can explain its structure and behaviour.
All AI suggestions were tested before inclusion.

## Bugs in demo/cluster_ploy.py

1) PCA was originally running on the non-standardised data because X_std doesn't appear after being defined. The change was: 
Z = pca.fit_transform(Z) -->  Z = pca.fit_transform(Z_std)

2) The script sorted the components by explained variance in ascending order and kept the first two, so it retained the two least informative components. Fixed by using PCA(n_components=2) on the standardised data, which keeps the two components with the largest explained variance.

3) The script ran kmeans on the 4D data rather than the 2D transformed data. The change was:
labels, centroids = kmeans(X_std, k=3, random_state=42) --> labels, centroids = kmeans(Z_reduced, k=3, random_state=42). 

4) In the plotting, the points were coloured by row rather than number. The change was: 
c=range(len(labels)) --> c=labels

5) The plot is never saved anywhere and thus was never closed. The easiest change was defining an output directory (OUTPUT_DIR = "demo_output") and saving the figure in it (plot_path = os.path.join(OUTPUT_DIR, "pca_clusters.png"), plt.savefig(plot_path, dpi=150)).

## What the corrected demo does

Ran with: (I'm using a MacBook)

    python3 demo/cluster_plot.py [path/to/data.csv>]

it defaults to data/demo_data.csv.

1) Reads the 4 numeric features "X1,...,X4" from the CSV as a pandas dataframe and converts the dataframe to a numpy array.
2) Standardises the features to mean 0 and standard deviation 1, so that every feature can contribute equally.
3) Applies PCA (Principle Component Analysis) to the standardised data and keeps the first 2 principle components i.e. the two that carry the most deviation.
4) Runs kmeans (with k=3 i.e. 3 centroids) on this 2D, reduced data.
5) Plots the data in the PC1-PC2 (Principle Component) plane, coloured by cluster, with the centroids marked and then saves that figure in a new directory, "demo_outupt" as a .png file: "pca_clusters.png" rather than opening a window. That way the demo runs through to completion without user interaction.

## Experiment: dispersion and cluster area

**Design:** Three clusters with fixed centers (an equilateral triangle of side 10) were simulated with "define_dataframe_structure" and "simulate_data". The dispersion was varied ("cluster_sdtd") over 14 values from 0.25 to 6, with 10 random seeds per value (300 points each). Each dataset was then clustered with cluster_makers "kmeans" (k=3, unstandardised so that the areas keep their original units), and the area of each cluster was measured as the area of its convex hull ("ConvexHull(...).volume", which is the area in 2D). Because a single random start occasionally converged to a poor solution (merging two true clusters), k-means was restarted 5 times per run and the lowest-intertia result kept. 

**Results:** Mean cluster area rose from about 1.1 at dispersion 0.25 to about 326 at dispersion 6 ("area_vs_dispersion.png"). The runs were split into two regimes at dispersion 10/6 ≈ 1.67 - with cluster centres 10 apart, this is where the regions within three standard deviations of neighbouring centres begin to meet. For well-separated clusters (dispersion < 1.67), the log-log slope is 2.00, i.e. area grows in proportion to the square of the dispersion, as expected, since scaling all distances by a factor c scales areas by c². Once the clusters overlap (dispersion ≥ 1.67, shaded in the plot), the slope falls to about 1.49: k-means divides the shared region between clusters with straight boundaries, so each hull is truncated ("example_hulls.png"). The change in slope coincides with the predicted threshold. Variability between repeats also grows with dispersion, partly because hull area is set by the outermost points, which are more extreme when the spread is larger.

**Limitations:** the three-standard-deviation threshold is a convention rather than a sharp boundary. Overlap increases gradually, so the bend in the curve is gradual and a single slope for the overlapping regime is a simplification.

**Conclusion.** Cluster area is governed by dispersion squared while clusters remain separated. Once clusters overlap, kmeans partitions limit further growth, so hull area no longer reflects the true spread of each group. A single kmeans start is also unreliable, so multiple restarts are needed.


## Task 5 note
I tested the robustness further on data/rogue_data.csv. Five groups with very different sizes, densities and shapes, plus 60 uniformly scattered noise points. The algorithm found all 5 points. The only caveat is that this algorithm only holds when the data dispersion is relatively low i.e. the groups don't overlap or nearly touch. This causes issues similar to what I found in the experiment in task 4.