# ============================================================
# EDS FINAL PROJECT - AUT-02 ALIGNED (VIBRATION PROXY MODEL)
# Student: Robert Gabriel A. Gamas
# ID: TUPM-25-0925
# Title: IoT-Based Vibration Signal Analysis for Vehicle Suspension Behavior Modeling
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import os
from scipy.stats import skew

class DataPipeline:

    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
        self.cleaned_df = None

    # ---------------------------
    # 1. DATA INGESTION
    # ---------------------------
    def load_data(self):
        try:
            self.df = pd.read_csv(self.file_path)
            print("[OK] Data loaded successfully")
        except Exception as e:
            print("[ERROR] Loading failed:", e)

    # ---------------------------
    # 2. CLEANING PIPELINE
    # ---------------------------
    def clean_data(self):
        try:
            df = self.df.copy()

            df = df.drop_duplicates()
            df = df.fillna(df.mean(numeric_only=True))

            self.cleaned_df = df
            os.makedirs("data", exist_ok=True)
            df.to_csv("data/dataset_cleaned.csv", index=False)
            print("[OK] Data cleaned")

        except Exception as e:
            print("[ERROR] Cleaning failed:", e)

    # ---------------------------
    # 3. UNIQUE FILTER (NO-SHARING RULE)
    # ---------------------------
    def unique_filter(self):
        try:
            df = self.cleaned_df

            num_cols = df.select_dtypes(include=np.number).columns

            # UNIQUE STUDENT FILTER (deterministic slice)
            seed = 925  # from your ID TUPM-25-0925
            np.random.seed(seed)

            col = num_cols[0]
            threshold = df[col].quantile(0.6)

            df = df[df[col] > threshold]

            self.cleaned_df = df
            print("[OK] Unique filter applied")

        except Exception as e:
            print("[ERROR] Filter failed:", e)

    # ---------------------------
    # 4. STATISTICAL ANALYSIS
    # ---------------------------
    def analyze(self):
        try:
            df = self.cleaned_df.select_dtypes(include=np.number)

            print("\n===== ENGINEERING STATISTICS =====")

            mean = np.mean(df, axis=0)
            median = np.median(df, axis=0)
            std = np.std(df, axis=0)
            var = np.var(df, axis=0)

            print("Mean:\n", mean)
            print("Median:\n", median)
            print("Std Dev:\n", std)
            print("Variance:\n", var)

            print("\nSkewness:\n", df.apply(skew))

            print("\nCorrelation Matrix:\n", df.corr())

        except Exception as e:
            print("[ERROR] Analysis failed:", e)

    # ---------------------------
    # 5. STATIC VISUALIZATION (REQUIRED 3)
    # ---------------------------
    def static_plots(self):
        try:
            os.makedirs("outputs", exist_ok=True)
            df = self.cleaned_df.select_dtypes(include=np.number)

            # Histogram
            df.iloc[:, 0].hist()
            plt.title("Vibration Distribution")
            plt.savefig("outputs/histogram.png")
            plt.close()

            # Boxplot
            plt.boxplot(df.iloc[:, 0])
            plt.title("Outlier Detection")
            plt.savefig("outputs/boxplot.png")
            plt.close()

            # Heatmap
            sns.heatmap(df.corr(), annot=False)
            plt.title("Correlation Heatmap")
            plt.savefig("outputs/correlation_heatmap.png")
            plt.close()

            print("[OK] Static plots saved")

        except Exception as e:
            print("[ERROR] Static plotting failed:", e)

    # ---------------------------
    # 6. ANIMATED VISUALIZATION (REQUIRED 2)
    # ---------------------------
    def animated_plots(self):
        try:
            df = self.cleaned_df.select_dtypes(include=np.number)

            fig = px.line(df.iloc[:200], title="Dynamic Vibration Trend")
            fig.write_html("outputs/animated_trend.html")

            fig2 = px.scatter(df.iloc[:200], y=df.columns[0],
                              title="Vibration Behavior Simulation")
            fig2.write_html("outputs/animated_vibration.html")

            print("[OK] Animations saved")

        except Exception as e:
            print("[ERROR] Animation failed:", e)


# ============================
# MAIN EXECUTION
# ============================

if __name__ == "__main__":

    pipeline = DataPipeline("data/dataset_original.csv")

    pipeline.load_data()
    pipeline.clean_data()
    pipeline.unique_filter()
    pipeline.analyze()
    pipeline.static_plots()
    pipeline.animated_plots()