import os
import sys
import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'sans-serif'

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
DIR_BASE = r"DIR_NAME"  # Replace with the actual base directory path
DIR_FLUX = os.path.join(DIR_BASE, "data_for_paper")
DIR_FIG = os.path.join(DIR_BASE, "plots")

ACE_MAIN_DIR = os.path.join(DIR_BASE, "ace_main")
sys.path.insert(0, ACE_MAIN_DIR)

try:
    from ace_main import ace
    ACE_AVAILABLE = True
except Exception as exc:
    ACE_AVAILABLE = False
    print(f"Warning: ACE functions not available: {exc}")


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
SITES = ["Dornburg", "Forst", "Mariensee", "Wendhausen"]
SITE_YEARS = {
    "Dornburg": [2019, 2020, 2021, 2022, 2023, 2024],
    "Forst": [2019, 2020, 2021, 2022, 2023, 2024],
    "Wendhausen": [2019, 2020, 2021, 2022, 2023, 2024],
    "Mariensee": [2019, 2020, 2021],
}

# label_in_plot, column_in_dataframe
PREDICTOR_CONFIG = [
    ("R$\mathrm{_{G}}$", "Rg"),
    ("TA", "Tair"),
    ("VPD", "VPD"),
    ("Ustar", "Ustar"),
    # ("WS", "WS"),
    # ("Rn", "Rn"),
]
PREDICTOR_XLABELS = {
    "R$\mathrm{_{G}}$": "R$\mathrm{_{G}}$ (W m$^{-2}$)",
    "TA": "TA (°C)",
    "VPD": "VPD (kPa)",
    "Ustar": "Ustar (m s$^{-1}$)",
    "WS": "WS (m s$^{-1}$)",
    "Rn": "Rn (W m$^{-2}$)",
}
TARGETS = ["NEE_U50", "ET_U50"]
POLY_FIT_DEGREE = 2
PLOT_FONT_SIZE = 16

# ACE algorithm parameters
WL = 5
OI = 100
II = 10
OCRIT = 10 * np.finfo(float).eps
ICRIT = 1e-4

dict_crops = {'Dornburg':{'years':[2019,2020,2021,2022,2023,2024],
                                'crop':['summer barley','summer barley','winter wheat','winter barley','winter rapeseed','winter wheat'],
                                'start':[datetime.datetime(2019,3,5),datetime.datetime(2020,3,28),datetime.datetime(2020,10,28),
                                         datetime.datetime(2021,10,2),datetime.datetime(2022,9,1),datetime.datetime(2023,10,1)],
                                'end':[datetime.datetime(2019,7,22,15,0),datetime.datetime(2020,8,12,15,0),datetime.datetime(2021,8,21,15,0),
                                       datetime.datetime(2022,8,15,15,0),datetime.datetime(2023,8,1,15,0),datetime.datetime(2024,7,15,15,0)]},
                 'Forst':{'years':[2019,2020,2021,2022,2023,2024],
                                'crop':['summer barley','bristle oat','winter wheat','winter barley','clover','winter wheat'],
                                'start':[datetime.datetime(2019,3,25),datetime.datetime(2020,3,17),datetime.datetime(2020,10,13),
                                         datetime.datetime(2021,9,24),datetime.datetime(2023,3,15),datetime.datetime(2024,3,15)],
                                'end':[datetime.datetime(2019,7,25,15,0),datetime.datetime(2020,7,31,15,0),datetime.datetime(2021,8,15,15,0),
                                       datetime.datetime(2022,7,4,15,0),datetime.datetime(2023,8,15,15,0),datetime.datetime(2024,8,15,15,0)]},
                 'Wendhausen':{'years':[2019,2020,2021,2022,2023,2024],
                                'crop':['maize','maize','summer barley','winter rapeseed','maize','summer barley'],
                                'start':[datetime.datetime(2019,4,18),datetime.datetime(2020,4,21),datetime.datetime(2021,3,29),
                                         datetime.datetime(2021,9,8),datetime.datetime(2023,4,26),datetime.datetime(2024,4,1)],
                                'end':[datetime.datetime(2019,10,23,15,0),datetime.datetime(2020,9,28,15,0),datetime.datetime(2021,7,30,15,0),
                                       datetime.datetime(2022,7,14,15,0),datetime.datetime(2023,9,26,15,0),datetime.datetime(2024,8,1,15,0)]}}


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def import_data_gapfilled_reduced(filedir):
    df = pd.read_csv(filedir, header=0, sep=",", index_col="Time", keep_date_col=True)
    df.index = pd.to_datetime(df.index, format="mixed", dayfirst=True)
    return df


def get_measured_data(df):
    return df[(df["NEE_U50_f.QC_gp"] == 0) & (df["LE_U50_f.QC_gp"] == 0)]


def crop_year_window(df, year):
    start = pd.Timestamp(f"{year - 1}-10-01 00:00")
    end = pd.Timestamp(f"{year}-09-30 23:30")
    return df.loc[start:end]


def crop_growing_season_window(df, site, year):
    if site not in dict_crops:
        return df.iloc[0:0]

    crop_data = dict_crops[site]
    if year not in crop_data["years"]:
        return df.iloc[0:0]

    idx = crop_data["years"].index(year)
    start = pd.Timestamp(crop_data["start"][idx])
    end = pd.Timestamp(crop_data["end"][idx])
    return df.loc[start:end]


def run_ace(df, target_col, predictor_cols):
    if not ACE_AVAILABLE:
        return None

    needed_cols = [target_col] + predictor_cols
    data = df[needed_cols].dropna().copy()

    if len(data) < 50:
        return None

    mu_ec = float(np.mean(data[target_col]))
    sigma_ec = float(np.std(data[target_col]))

    n_samples = len(data)
    n_predictors = len(predictor_cols)
    x_data = np.vstack([data[target_col].values] + [data[p].values for p in predictor_cols])

    try:
        psi, phi, face, slope = ace(
            x_data,
            n_samples,
            n_predictors,
            WL,
            OI,
            II,
            OCRIT,
            ICRIT,
            mu_ec,
            sigma_ec,
            shol=False,
            shil=False,
        )
    except Exception:
        return None

    phi_predictors = phi[1:, :]
    return {
        "correlation": psi,
        "slope": slope,
        "n_samples": n_samples,
        "data": data,
        "phi_predictors": phi_predictors,
    }


def fit_line_from_phi(x, y, degree=2, min_samples=30, n_points=200):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if x.size < min_samples:
        return None, None

    if np.unique(x).size <= degree:
        return None, None

    try:
        coeffs = np.polyfit(x, y, degree)
    except Exception:
        return None, None

    x_min = np.nanmin(x)
    x_max = np.nanmax(x)
    if not np.isfinite(x_min) or not np.isfinite(x_max) or x_min == x_max:
        return None, None

    x_fit = np.linspace(x_min, x_max, n_points)
    y_fit = np.polyval(coeffs, x_fit)

    return x_fit, y_fit


def create_site_ace_panel(site, df_af, df_mc, years, output_dir, season_mode="full_year"):
    # Define which predictors to plot for each site
    if site == "Dornburg":
        predictors_to_plot = PREDICTOR_CONFIG[:4]  # Rg, Ta, VPD, Ustar
    else:  # Forst, Mariensee, Wendhausen
        predictors_to_plot = PREDICTOR_CONFIG[:3]  # Rg, Ta, VPD
    
    n_rows = len(years)
    n_cols = len(TARGETS) * len(predictors_to_plot)
    x_axis_settings = {
        "Rg": {"xlim": (0, 1000), "xticks": [0, 400, 800]},
        "Ta": {"xlim": (-10, 35), "xticks": [-5, 5, 15, 25]},
        "VPD": {"xlim": (0, 5), "xticks": [1, 3, 5]},
        "Ustar": {"xlim": (0, 1.5), "xticks": [0.4, 0.8, 1.2]},
    }

    # Filter out 2019 for Dornburg site and 2020 for Wendhausen
    years_to_plot = [y for y in years if not (site == "Dornburg" and y == 2019) and not (site == "Wendhausen" and y == 2020)
                     and not (site == "Dornburg" and y == 2021) and not (site == "Forst" and y == 2019)]
    n_rows = len(years_to_plot)
    
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(2.8 * n_cols, 2.5 * n_rows),
        squeeze=False,
    )

    line_styles = {
        "AF": {"color": "#1f77b4", "linestyle": "-", "linewidth": 2.0},
        "MC": {"color": "#ff7f0e", "linestyle": "--", "linewidth": 2.0},
    }
    marker_styles = {
        "AF": {"color": "#1f77b4", "s": 8, "alpha": 0.35, "marker": "o"},
        "MC": {"color": "#ff7f0e", "s": 8, "alpha": 0.35, "marker": "o"},
    }

    for row_idx, year in enumerate(years_to_plot):
        if season_mode == "growing_season":
            df_af_year = crop_growing_season_window(df_af, site, year)
            df_mc_year = crop_growing_season_window(df_mc, site, year)
        else:
            df_af_year = crop_year_window(df_af, year)
            df_mc_year = crop_year_window(df_mc, year)

        # Skip MC data for Dornburg 2021
        if site == "Dornburg" and year == 2021:
            df_mc_year = df_mc_year.iloc[0:0]

        for t_idx, target in enumerate(TARGETS):
            predictor_cols = [pred_col for _, pred_col in PREDICTOR_CONFIG]

            ace_af = run_ace(df_af_year, target, predictor_cols)
            ace_mc = run_ace(df_mc_year, target, predictor_cols)
            
            try:
                slope_af = ace_af["slope"]
                corr_af = ace_af["correlation"]
                slope_mc = ace_mc["slope"]
                corr_mc = ace_mc["correlation"]
                
                # Save to file
                output_txt = os.path.join(output_dir, "ace_year_panels", site, "slopes_correlations.txt")
                os.makedirs(os.path.dirname(output_txt), exist_ok=True)
                with open(output_txt, "a") as f:
                    f.write(f"{site},{year},{target},AF,{slope_af:.6f},{corr_af:.6f}\n")
                    f.write(f"{site},{year},{target},MC,{slope_mc:.6f},{corr_mc:.6f}\n")
            except:
                pass

            for p_idx, (pred_label, pred_col) in enumerate(predictors_to_plot):
                col_idx = t_idx * len(predictors_to_plot) + p_idx
                ax = axes[row_idx, col_idx]

                has_any_plot = False

                if ace_af is not None:
                    x_af = ace_af["data"][pred_col].values
                    y_af = ace_af["phi_predictors"][p_idx, :]

                    valid_af = np.isfinite(x_af) & np.isfinite(y_af)
                    if np.any(valid_af):
                        ax.scatter(x_af[valid_af], y_af[valid_af], **marker_styles["AF"])
                        has_any_plot = True

                    x_fit_af, y_fit_af = fit_line_from_phi(x_af, y_af, degree=POLY_FIT_DEGREE)
                    if x_fit_af is not None:
                        ax.plot(x_fit_af, y_fit_af, label="AF", **line_styles["AF"])
                        has_any_plot = True

                if ace_mc is not None:
                    x_mc = ace_mc["data"][pred_col].values
                    y_mc = ace_mc["phi_predictors"][p_idx, :]

                    valid_mc = np.isfinite(x_mc) & np.isfinite(y_mc)
                    if np.any(valid_mc):
                        ax.scatter(x_mc[valid_mc], y_mc[valid_mc], **marker_styles["MC"])
                        has_any_plot = True

                    x_fit_mc, y_fit_mc = fit_line_from_phi(x_mc, y_mc, degree=POLY_FIT_DEGREE)
                    if x_fit_mc is not None:
                        ax.plot(x_fit_mc, y_fit_mc, label="MC", **line_styles["MC"])
                        has_any_plot = True

                if row_idx == 0:
                    ax.set_title(f"{target.replace('_U50', '')} - {pred_label}", fontsize=PLOT_FONT_SIZE)

                if col_idx == 0:
                    ax.set_ylabel(f"{year}\n$\\phi$", fontsize=PLOT_FONT_SIZE)

                if row_idx == n_rows - 1:
                    ax.set_xlabel(PREDICTOR_XLABELS.get(pred_label, pred_label), fontsize=PLOT_FONT_SIZE)

                ax.grid(True, alpha=0.25)
                ax.tick_params(labelsize=PLOT_FONT_SIZE, labelbottom=(row_idx == n_rows - 1))

                if not has_any_plot:
                    ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes, fontsize=PLOT_FONT_SIZE)

    n_predictors_plot = len(predictors_to_plot)
    for p_idx, (pred_label, _) in enumerate(predictors_to_plot):
        settings = x_axis_settings.get(pred_label)
        if settings is None:
            continue

        xlim = settings["xlim"]
        xticks = settings["xticks"]
        for row_idx in range(n_rows):
            for t_idx in range(len(TARGETS)):
                col_idx = t_idx * n_predictors_plot + p_idx
                ax = axes[row_idx, col_idx]
                ax.set_xlim(*xlim)
                ax.set_xticks(xticks)

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker=marker_styles["AF"]["marker"],
            linestyle="None",
            markerfacecolor=marker_styles["AF"]["color"],
            markeredgecolor=marker_styles["AF"]["color"],
            markersize=6,
            alpha=marker_styles["AF"]["alpha"],
            label="AF points",
        ),
        plt.Line2D(
            [0],
            [0],
            marker=marker_styles["MC"]["marker"],
            linestyle="None",
            markerfacecolor=marker_styles["MC"]["color"],
            markeredgecolor=marker_styles["MC"]["color"],
            markersize=6,
            alpha=marker_styles["MC"]["alpha"],
            label="MC points",
        ),
        plt.Line2D([0], [0], label="AF fit", **line_styles["AF"]),
        plt.Line2D([0], [0], label="MC fit", **line_styles["MC"]),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=4,
        frameon=False,
        fontsize=PLOT_FONT_SIZE,
    )

    fig.tight_layout(rect=[0, 0.05, 1, 1])

    site_dir = os.path.join(output_dir, "ace_year_panels", site)
    os.makedirs(site_dir, exist_ok=True)
    if season_mode == "growing_season":
        out_file = os.path.join(site_dir, f"ace_panel_{site}_AF_MC_fitted_lines_growing_season.png")
    else:
        out_file = os.path.join(site_dir, f"ace_panel_{site}_AF_MC_fitted_lines.png")
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    fig.align_ylabels()
    plt.close(fig)
    print(f"Saved panel: {out_file}")

#%%
def main():
    if not ACE_AVAILABLE:
        print("ACE not available. Check ace_main import path.")
        return

    for site in SITES:
        print(f"Processing site: {site}")
        df_af = import_data_gapfilled_reduced(os.path.join(DIR_FLUX, f"{site}_AF.csv"))
        df_mc = import_data_gapfilled_reduced(os.path.join(DIR_FLUX, f"{site}_MC.csv"))

        df_af = get_measured_data(df_af)
        df_mc = get_measured_data(df_mc)

        years = SITE_YEARS[site]
        create_site_ace_panel(site, df_af, df_mc, years, DIR_FIG, season_mode="full_year")

        if site != "Mariensee":
            gs_years = dict_crops[site]["years"]
            create_site_ace_panel(site, df_af, df_mc, gs_years, DIR_FIG, season_mode="growing_season")

    # After having processed all sites, take slopes and correlations from the saved txt and merge them together
    # in a .csv
    all_data = []
    for site in SITES:
        txt_file = os.path.join(DIR_FIG, "ace_year_panels", site, "slopes_correlations.txt")
        if os.path.exists(txt_file):
            df_site = pd.read_csv(txt_file, header=None, names=["site", "year", "target", "treatment", "slope", "correlation"])
            all_data.append(df_site)

    if all_data:
        df_merged = pd.concat(all_data, ignore_index=True)
        output_csv = os.path.join(DIR_FIG, "ace_year_panels", "all_slopes_correlations.csv")
        df_merged.to_csv(output_csv, index=False)
        print(f"Merged results saved to: {output_csv}")


if __name__ == "__main__":
    main()

#%% Prepare Latex table.
"all_slopes_correlations.csv"
# Load and prepare data
df_results = pd.read_csv(os.path.join(DIR_FIG, "ace_year_panels", "all_slopes_correlations.csv"))

# Create pivot structure
years = [2019, 2020, 2021, 2022, 2023, 2024]
sites = ["Dornburg", "Forst", "Mariensee", "Wendhausen"]
treatments = ["AF", "MC"]

# Build table data
table_data = []
for site in sites:
    for treatment in treatments:
        row = [f"{site} {treatment}"]
        for target in ["NEE_U50", "ET_U50"]:
            for year in years:
                mask = (df_results["site"] == site) & \
                       (df_results["treatment"] == treatment) & \
                       (df_results["target"] == target) & \
                       (df_results["year"] == year)
                
                if mask.any():
                    slope = df_results.loc[mask, "slope"].values[0]
                    corr = df_results.loc[mask, "correlation"].values[0]
                    row.append(f"{slope:.3f} / {corr:.3f}")
                else:
                    row.append("-")
        table_data.append(row)

# Create DataFrame for LaTeX
cols = ["Station"] + [f"{t} {y}" for t in ["NEE", "ET"] for y in years]
df_table = pd.DataFrame(table_data, columns=cols)

# Generate LaTeX table
latex_str = df_table.to_latex(index=False, escape=False)
print(latex_str)

# Save to file
output_latex = os.path.join(DIR_FIG, "ace_year_panels", "table_slopes_correlations.tex")
with open(output_latex, "w") as f:
    f.write(latex_str)
print(f"LaTeX table saved to: {output_latex}")
# Save the formatted table to CSV as well
output_csv_table = os.path.join(DIR_FIG, "ace_year_panels", "table_slopes_correlations.csv")
df_table.to_csv(output_csv_table, index=False)
print(f"Table saved to: {output_csv_table}")

# Load all data and create panel
dataframes = {}
for site in SITES:
    df_af = import_data_gapfilled_reduced(os.path.join(DIR_FLUX, f"{site}_AF.csv"))
    df_mc = import_data_gapfilled_reduced(os.path.join(DIR_FLUX, f"{site}_MC.csv"))
    df_af = get_measured_data(df_af)
    df_mc = get_measured_data(df_mc)
    dataframes[site] = {"AF": df_af, "MC": df_mc}

#%% ACE separating winter and summer crops.
import cmcrameri.cm as cmc
def create_winter_summer_crops_ace_panel(sites, dataframes, output_dir):
    """
    Create a panel plot with ACE results separating winter and summer crops.
    Rows: sites (Dornburg, Forst, Wendhausen)
    Columns: NEE (Rg, Ta, VPD) + ET (Rg, Ta, VPD)
    Within each subplot: AF winter, AF summer, MC winter, MC summer
    """
    # Filter out Mariensee
    sites_to_plot = [s for s in sites if s != "Mariensee"]
    n_rows = len(sites_to_plot)
    n_cols = 6  # 3 predictors × 2 targets
    
    x_axis_settings = {
        "Rg": {"xlim": (0, 1000), "xticks": [0, 400, 800]},
        "Ta": {"xlim": (-10, 35), "xticks": [-5, 5, 15, 25]},
        "VPD": {"xlim": (0, 5), "xticks": [1, 3, 5]},
    }

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(2.8 * n_cols, 2.5 * n_rows),
        squeeze=False,
    )
    
    line_styles = {
        "AF_winter": {"color": "black", "linestyle": "-", "linewidth": 2},
        "AF_summer": {"color": "black", "linestyle": "--", "linewidth": 2},
        "MC_winter": {"color": "black", "linestyle": "-.", "linewidth": 2},
        "MC_summer": {"color": "black", "linestyle": ":", "linewidth": 2},
    }
    marker_styles = {
        "AF_winter": {"color": cmc.vik(0.15), "s": 18, "alpha": 0.45, "marker": "o"},
        "AF_summer": {"color": cmc.vik(0.85), "s": 18, "alpha": 0.45, "marker": "^"},
        "MC_winter": {"color": cmc.vik(0.35), "s": 18, "alpha": 0.45, "marker": "s"},
        "MC_summer": {"color": cmc.vik(0.65), "s": 18, "alpha": 0.45, "marker": "D"},
    }

    predictor_cols = [pred_col for _, pred_col in PREDICTOR_CONFIG]
    predictors_to_plot = PREDICTOR_CONFIG[:3]  # Rg, Ta, VPD
    
    # Define winter and summer crops
    winter_crops = ["winter wheat", "winter rapeseed", "winter barley"]
    summer_crops = ["summer barley", "maize", "bristle oat", "clover"]
    
    # Store results for saving
    results_data = []
    fits_data = []

    for row_idx, site in enumerate(sites_to_plot):
        df_af_all = dataframes[site]["AF"]
        df_mc_all = dataframes[site]["MC"]
        
        # Separate data by crop type and treatment
        df_af_winter = pd.DataFrame()
        df_af_summer = pd.DataFrame()
        df_mc_winter = pd.DataFrame()
        df_mc_summer = pd.DataFrame()
        
        for year in dict_crops[site]["years"]:
            crop = dict_crops[site]["crop"][dict_crops[site]["years"].index(year)]
            df_af_year = crop_growing_season_window(df_af_all, site, year)
            df_mc_year = crop_growing_season_window(df_mc_all, site, year)
            
            if crop in winter_crops:
                df_af_winter = pd.concat([df_af_winter, df_af_year])
                df_mc_winter = pd.concat([df_mc_winter, df_mc_year])
            elif crop in summer_crops:
                df_af_summer = pd.concat([df_af_summer, df_af_year])
                df_mc_summer = pd.concat([df_mc_summer, df_mc_year])
        
        # Run ACE for each combination
        for target_idx, target in enumerate(TARGETS):
            ace_af_winter = run_ace(df_af_winter, target, predictor_cols)
            ace_af_summer = run_ace(df_af_summer, target, predictor_cols)
            ace_mc_winter = run_ace(df_mc_winter, target, predictor_cols)
            ace_mc_summer = run_ace(df_mc_summer, target, predictor_cols)
            
            # Save slopes and correlations
            for ace_result, crop_type, treatment in [
                (ace_af_winter, "winter", "AF"),
                (ace_af_summer, "summer", "AF"),
                (ace_mc_winter, "winter", "MC"),
                (ace_mc_summer, "summer", "MC"),
            ]:
                if ace_result is not None:
                    results_data.append({
                        "site": site,
                        "crop_type": crop_type,
                        "target": target,
                        "treatment": treatment,
                        "slope": ace_result["slope"],
                        "correlation": ace_result["correlation"],
                    })
            
            for pred_idx, (pred_label, pred_col) in enumerate(predictors_to_plot):
                col_idx = target_idx * len(predictors_to_plot) + pred_idx
                ax = axes[row_idx, col_idx]
                has_any_plot = False
                fit_lines_to_plot = []
                
                # First pass: plot all scatter points
                ace_data = [
                    (ace_af_winter, "AF_winter"),
                    (ace_af_summer, "AF_summer"),
                    (ace_mc_winter, "MC_winter"),
                    (ace_mc_summer, "MC_summer"),
                ]
                
                for ace_result, key in ace_data:
                    if ace_result is not None:
                        x = ace_result["data"][pred_col].values
                        y = ace_result["phi_predictors"][pred_idx, :]
                        
                        valid = np.isfinite(x) & np.isfinite(y)
                        if np.any(valid):
                            ax.scatter(x[valid], y[valid], **marker_styles[key])
                            has_any_plot = True
                        
                        x_fit, y_fit = fit_line_from_phi(x, y, degree=POLY_FIT_DEGREE)
                        if x_fit is not None:
                            fit_lines_to_plot.append((x_fit, y_fit, key, x[valid], y[valid]))
                            has_any_plot = True
                            
                            # Store fit data
                            crop_type = "winter" if "winter" in key else "summer"
                            treatment = "AF" if "AF" in key else "MC"
                            coeffs = np.polyfit(x[valid], y[valid], POLY_FIT_DEGREE)
                            fits_data.append({
                                "site": site,
                                "crop_type": crop_type,
                                "target": target,
                                "treatment": treatment,
                                "predictor": pred_label,
                                "x_min": float(np.min(x_fit)),
                                "x_max": float(np.max(x_fit)),
                                "rmse": float(np.sqrt(np.mean((y[valid] - np.polyval(coeffs, x[valid]))**2))),
                                "r2": float(1 - (np.sum((y[valid] - np.polyval(coeffs, x[valid]))**2) / np.sum((y[valid] - np.mean(y[valid]))**2))),
                                "n_points": len(x_fit),
                                "coeff_quadratic": float(coeffs[0]),
                                "coeff_linear": float(coeffs[1]),
                                "coeff_constant": float(coeffs[2]),
                            })
                
                # Second pass: plot all fit lines on top
                for x_fit, y_fit, key, _, _ in fit_lines_to_plot:
                    ax.plot(x_fit, y_fit, label=key.replace("_", " "), **line_styles[key], zorder=10)
                
                if row_idx == 0:
                    ax.set_title(f"{target.replace('_U50', '')} - {pred_label}", fontsize=PLOT_FONT_SIZE)
                
                if col_idx == 0:
                    ax.set_ylabel(f"{site}\n$\\phi$", fontsize=PLOT_FONT_SIZE)
                
                if row_idx == n_rows - 1:
                    ax.set_xlabel(PREDICTOR_XLABELS.get(pred_label, pred_label), fontsize=PLOT_FONT_SIZE)
                
                ax.grid(True, alpha=0.25)
                ax.tick_params(labelsize=PLOT_FONT_SIZE, labelbottom=(row_idx == n_rows - 1))
                
                settings = x_axis_settings.get(pred_label)
                if settings is not None:
                    ax.set_xlim(*settings["xlim"])
                    ax.set_xticks(settings["xticks"])
                
                if not has_any_plot:
                    ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes, fontsize=PLOT_FONT_SIZE)
    
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=cmc.vik(0.15), markeredgecolor=cmc.vik(0.15), markersize=7, alpha=0.45, label="AF winter"),
        plt.Line2D([0], [0], marker="^", linestyle="None", markerfacecolor=cmc.vik(0.85), markeredgecolor=cmc.vik(0.85), markersize=7, alpha=0.45, label="AF summer"),
        plt.Line2D([0], [0], marker="s", linestyle="None", markerfacecolor=cmc.vik(0.35), markeredgecolor=cmc.vik(0.35), markersize=7, alpha=0.45, label="MC winter"),
        plt.Line2D([0], [0], marker="D", linestyle="None", markerfacecolor=cmc.vik(0.65), markeredgecolor=cmc.vik(0.65), markersize=7, alpha=0.45, label="MC summer"),
        plt.Line2D([0], [0], color="black", linestyle="-", linewidth=2.2, label="AF winter fit"),
        plt.Line2D([0], [0], color="black", linestyle="--", linewidth=2.2, label="AF summer fit"),
        plt.Line2D([0], [0], color="black", linestyle="-.", linewidth=2.2, label="MC winter fit"),
        plt.Line2D([0], [0], color="black", linestyle=":", linewidth=2.4, label="MC summer fit"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=False, fontsize=PLOT_FONT_SIZE)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    
    fig.align_ylabels()
    out_file = os.path.join(output_dir, "ace_winter_summer_crops_panel.png")
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved winter/summer crops panel: {out_file}")
    
    # Save results to CSV
    if results_data:
        df_results = pd.DataFrame(results_data)
        output_csv = os.path.join(output_dir, "ace_winter_summer_crops", "slopes_correlations.csv")
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        df_results.to_csv(output_csv, index=False)
        print(f"Saved winter/summer results to: {output_csv}")
    
    # Save fits data to CSV
    if fits_data:
        df_fits = pd.DataFrame(fits_data)
        output_fits_csv = os.path.join(output_dir, "ace_winter_summer_crops", "fits_data.csv")
        os.makedirs(os.path.dirname(output_fits_csv), exist_ok=True)
        df_fits.to_csv(output_fits_csv, index=False)
        print(f"Saved fits data to: {output_fits_csv}")

create_winter_summer_crops_ace_panel(SITES, dataframes, DIR_FIG)

#%% Create LaTeX table for winter/summer crops
csv_file = os.path.join(DIR_FIG, "ace_winter_summer_crops", "slopes_correlations.csv")
if os.path.exists(csv_file):
    df_results = pd.read_csv(csv_file)
    
    # Create pivot table
    table_data = []
    for site in ["Dornburg", "Forst", "Wendhausen"]:
        for crop_type in ["winter", "summer"]:
            for treatment in ["AF", "MC"]:
                row = [f"{site} {crop_type.capitalize()} {treatment}"]
                for target in ["NEE_U50", "ET_U50"]:
                    mask = (df_results["site"] == site) & \
                           (df_results["crop_type"] == crop_type) & \
                           (df_results["treatment"] == treatment) & \
                           (df_results["target"] == target)
                    
                    if mask.any():
                        slope = df_results.loc[mask, "slope"].values[0]
                        corr = df_results.loc[mask, "correlation"].values[0]
                        row.append(f"{slope:.3f} / {corr:.3f}")
                    else:
                        row.append("-")
                table_data.append(row)
    
    df_table = pd.DataFrame(table_data, columns=["Station", "NEE_U50", "ET_U50"])
    
    # Save LaTeX table
    latex_str = df_table.to_latex(index=False, escape=False)
    output_latex = os.path.join(DIR_FIG, "ace_winter_summer_crops", "table_slopes_correlations.tex")
    os.makedirs(os.path.dirname(output_latex), exist_ok=True)
    with open(output_latex, "w") as f:
        f.write(latex_str)
    print(f"LaTeX table saved to: {output_latex}")
    
    # Save CSV table
    output_csv_table = os.path.join(DIR_FIG, "ace_winter_summer_crops", "table_slopes_correlations.csv")
    df_table.to_csv(output_csv_table, index=False)
    print(f"Table saved to: {output_csv_table}")


#%% Make panel including Mariensee.
def create_winter_summer_crops_ace_panel(sites, dataframes, output_dir):
    """
    Create a panel plot with ACE results separating winter and summer crops.
    Rows: sites (Dornburg, Forst, Wendhausen, Mariensee)
    Columns: NEE (Rg, Ta, VPD) + ET (Rg, Ta, VPD)
    Within each subplot: AF winter, AF summer, MC winter, MC summer (or AF, MC for Mariensee)
    """
    # Include all sites
    # sites_to_plot = [s for s in sites if s != "Mariensee"] + ["Mariensee"]
    sites_to_plot = [s for s in sites]
    n_rows = len(sites_to_plot)
    n_cols = 6  # 3 predictors × 2 targets
    
    x_axis_settings = {
        "Rg": {"xlim": (0, 1000), "xticks": [0, 400, 800]},
        "Ta": {"xlim": (-10, 35), "xticks": [-5, 5, 15, 25]},
        "VPD": {"xlim": (0, 5), "xticks": [1, 3, 5]},
    }

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(2.8 * n_cols, 2.5 * n_rows),
        squeeze=False,
    )
    
    line_styles = {
        "AF_winter": {"color": "black", "linestyle": "-", "linewidth": 2},
        "AF_summer": {"color": "black", "linestyle": "--", "linewidth": 2},
        "OC_winter": {"color": "black", "linestyle": "-.", "linewidth": 2},
        "OC_summer": {"color": "black", "linestyle": ":", "linewidth": 2},
        "AF_grassland": {"color": "black", "linestyle": "-", "linewidth": 2},
        "OC_grassland": {"color": "black", "linestyle": "-.", "linewidth": 2},
    }
    marker_styles = {
        "AF_winter": {"color": cmc.vik(0.15), "s": 18, "alpha": 0.45, "marker": "o"},
        "AF_summer": {"color": cmc.vik(0.85), "s": 18, "alpha": 0.45, "marker": "^"},
        "OC_winter": {"color": cmc.vik(0.35), "s": 18, "alpha": 0.45, "marker": "s"},
        "OC_summer": {"color": cmc.vik(0.65), "s": 18, "alpha": 0.45, "marker": "D"},
        "AF_grassland": {"color": cmc.vik(0.25), "s": 18, "alpha": 0.45, "marker": "o"},
        "OC_grassland": {"color": cmc.vik(0.75), "s": 18, "alpha": 0.45, "marker": "s"},
    }

    predictor_cols = [pred_col for _, pred_col in PREDICTOR_CONFIG]
    predictors_to_plot = PREDICTOR_CONFIG[:3]  # Rg, Ta, VPD
    
    # Define winter and summer crops
    winter_crops = ["winter wheat", "winter rapeseed", "winter barley"]
    summer_crops = ["summer barley", "maize", "bristle oat", "clover"]
    
    # Store results for saving
    results_data = []
    fits_data = []

    for row_idx, site in enumerate(sites_to_plot):
        df_af_all = dataframes[site]["AF"]
        df_mc_all = dataframes[site]["MC"]
        
        if site == "Mariensee":
            # For Mariensee, use all data (grassland, no seasonal separation)
            df_af_data = df_af_all
            df_mc_data = df_mc_all
            ace_groups = [
                (df_af_data, "AF_grassland"),
                (df_mc_data, "OC_grassland"),
            ]
        else:
            # Separate data by crop type and treatment
            df_af_winter = pd.DataFrame()
            df_af_summer = pd.DataFrame()
            df_mc_winter = pd.DataFrame()
            df_mc_summer = pd.DataFrame()
            
            for year in dict_crops[site]["years"]:
                crop = dict_crops[site]["crop"][dict_crops[site]["years"].index(year)]
                df_af_year = crop_growing_season_window(df_af_all, site, year)
                df_mc_year = crop_growing_season_window(df_mc_all, site, year)
                
                if crop in winter_crops:
                    df_af_winter = pd.concat([df_af_winter, df_af_year])
                    df_mc_winter = pd.concat([df_mc_winter, df_mc_year])
                elif crop in summer_crops:
                    df_af_summer = pd.concat([df_af_summer, df_af_year])
                    df_mc_summer = pd.concat([df_mc_summer, df_mc_year])
            
            ace_groups = [
                (df_af_winter, "AF_winter"),
                (df_af_summer, "AF_summer"),
                (df_mc_winter, "OC_winter"),
                (df_mc_summer, "OC_summer"),
            ]
        
        # Run ACE for each combination
        for target_idx, target in enumerate(TARGETS):
            ace_results = {}
            for df_group, group_key in ace_groups:
                ace_results[group_key] = run_ace(df_group, target, predictor_cols)
            
            # Save slopes and correlations
            for group_key, ace_result in ace_results.items():
                if ace_result is not None:
                    if site == "Mariensee":
                        crop_type = "grassland"
                        treatment = "AF" if "AF" in group_key else "OC"
                    else:
                        crop_type = "winter" if "winter" in group_key else "summer"
                        treatment = "AF" if "AF" in group_key else "OC"
                    
                    results_data.append({
                        "site": site,
                        "crop_type": crop_type,
                        "target": target,
                        "treatment": treatment,
                        "slope": ace_result["slope"],
                        "correlation": ace_result["correlation"],
                    })
            
            for pred_idx, (pred_label, pred_col) in enumerate(predictors_to_plot):
                col_idx = target_idx * len(predictors_to_plot) + pred_idx
                ax = axes[row_idx, col_idx]
                has_any_plot = False
                fit_lines_to_plot = []
                
                # First pass: plot all scatter points
                for df_group, group_key in ace_groups:
                    ace_result = ace_results[group_key]
                    if ace_result is not None:
                        x = ace_result["data"][pred_col].values
                        y = ace_result["phi_predictors"][pred_idx, :]
                        
                        valid = np.isfinite(x) & np.isfinite(y)
                        if np.any(valid):
                            ax.scatter(x[valid], y[valid], **marker_styles[group_key])
                            has_any_plot = True
                        
                        x_fit, y_fit = fit_line_from_phi(x, y, degree=POLY_FIT_DEGREE)
                        if x_fit is not None:
                            fit_lines_to_plot.append((x_fit, y_fit, group_key, x[valid], y[valid]))
                            has_any_plot = True
                            
                            # Store fit data
                            if site == "Mariensee":
                                crop_type = "grassland"
                                treatment = "AF" if "AF" in group_key else "OC"
                            else:
                                crop_type = "winter" if "winter" in group_key else "summer"
                                treatment = "AF" if "AF" in group_key else "OC"
                            
                            coeffs = np.polyfit(x[valid], y[valid], POLY_FIT_DEGREE)
                            fits_data.append({
                                "site": site,
                                "crop_type": crop_type,
                                "target": target,
                                "treatment": treatment,
                                "predictor": pred_label,
                                "x_min": float(np.min(x_fit)),
                                "x_max": float(np.max(x_fit)),
                                "rmse": float(np.sqrt(np.mean((y[valid] - np.polyval(coeffs, x[valid]))**2))),
                                "r2": float(1 - (np.sum((y[valid] - np.polyval(coeffs, x[valid]))**2) / np.sum((y[valid] - np.mean(y[valid]))**2))),
                                "n_points": len(x_fit),
                                "coeff_quadratic": float(coeffs[0]),
                                "coeff_linear": float(coeffs[1]),
                                "coeff_constant": float(coeffs[2]),
                            })
                
                # Second pass: plot all fit lines on top
                for x_fit, y_fit, group_key, _, _ in fit_lines_to_plot:
                    ax.plot(x_fit, y_fit, label=group_key.replace("_", " "), **line_styles[group_key], zorder=10)
                
                if row_idx == 0:
                    ax.set_title(f"{target.replace('_U50', '')} - {pred_label}", fontsize=PLOT_FONT_SIZE)
                
                if col_idx == 0:
                    ax.set_ylabel(f"{site}\n$\\phi$", fontsize=PLOT_FONT_SIZE)
                
                if row_idx == n_rows - 1:
                    ax.set_xlabel(PREDICTOR_XLABELS.get(pred_label, pred_label), fontsize=PLOT_FONT_SIZE)
                
                ax.grid(True, alpha=0.25)
                ax.tick_params(labelsize=PLOT_FONT_SIZE, labelbottom=(row_idx == n_rows - 1))
                
                settings = x_axis_settings.get(pred_label)
                if settings is not None:
                    ax.set_xlim(*settings["xlim"])
                    ax.set_xticks(settings["xticks"])
                
                if not has_any_plot:
                    ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes, fontsize=PLOT_FONT_SIZE)
    
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=cmc.vik(0.15), markeredgecolor=cmc.vik(0.15), markersize=7, alpha=0.45, label="AF winter"),
        plt.Line2D([0], [0], marker="^", linestyle="None", markerfacecolor=cmc.vik(0.85), markeredgecolor=cmc.vik(0.85), markersize=7, alpha=0.45, label="AF summer"),
        plt.Line2D([0], [0], marker="s", linestyle="None", markerfacecolor=cmc.vik(0.35), markeredgecolor=cmc.vik(0.35), markersize=7, alpha=0.45, label="OC winter"),
        plt.Line2D([0], [0], marker="D", linestyle="None", markerfacecolor=cmc.vik(0.65), markeredgecolor=cmc.vik(0.65), markersize=7, alpha=0.45, label="OC summer"),
        plt.Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=cmc.vik(0.25), markeredgecolor=cmc.vik(0.25), markersize=7, alpha=0.45, label="AF grassland"),
        plt.Line2D([0], [0], marker="s", linestyle="None", markerfacecolor=cmc.vik(0.75), markeredgecolor=cmc.vik(0.75), markersize=7, alpha=0.45, label="OC grassland"),
        plt.Line2D([0], [0], color="black", linestyle="-", linewidth=2.2, label="AF winter / grassland fit"),
        plt.Line2D([0], [0], color="black", linestyle="--", linewidth=2.2, label="AF summer fit"),
        plt.Line2D([0], [0], color="black", linestyle="-.", linewidth=2.2, label="OC winter / OG fit"),
        plt.Line2D([0], [0], color="black", linestyle=":", linewidth=2.4, label="OC summer fit"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=5, frameon=False, fontsize=PLOT_FONT_SIZE)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    
    fig.align_ylabels()
    out_file = os.path.join(output_dir, "ace_winter_summer_crops_panel.png")
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved winter/summer crops panel: {out_file}")
    
    # Save results to CSV
    if results_data:
        df_results = pd.DataFrame(results_data)
        output_csv = os.path.join(output_dir, "ace_winter_summer_crops", "slopes_correlations.csv")
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        df_results.to_csv(output_csv, index=False)
        print(f"Saved winter/summer results to: {output_csv}")
    
    # Save fits data to CSV
    if fits_data:
        df_fits = pd.DataFrame(fits_data)
        output_fits_csv = os.path.join(output_dir, "ace_winter_summer_crops", "fits_data.csv")
        os.makedirs(os.path.dirname(output_fits_csv), exist_ok=True)
        df_fits.to_csv(output_fits_csv, index=False)
        print(f"Saved fits data to: {output_fits_csv}")

create_winter_summer_crops_ace_panel(SITES, dataframes, DIR_FIG)

#%% Create LaTeX table for winter/summer crops
csv_file = os.path.join(DIR_FIG, "ace_winter_summer_crops", "slopes_correlations.csv")
if os.path.exists(csv_file):
    df_results = pd.read_csv(csv_file)
    
    # Create pivot table
    table_data = []
    for site in ["Dornburg", "Forst", "Wendhausen", "Mariensee"]:
        if site == "Mariensee":
            crop_types = ["grassland"]
        else:
            crop_types = ["winter", "summer"]
        
        for crop_type in crop_types:
            for treatment in ["AF", "OC"]:
                row = [f"{site} {crop_type.capitalize()} {treatment}"]
                for target in ["NEE_U50", "ET_U50"]:
                    mask = (df_results["site"] == site) & \
                           (df_results["crop_type"] == crop_type) & \
                           (df_results["treatment"] == treatment) & \
                           (df_results["target"] == target)
                    
                    if mask.any():
                        slope = df_results.loc[mask, "slope"].values[0]
                        corr = df_results.loc[mask, "correlation"].values[0]
                        row.append(f"{slope:.3f} / {corr:.3f}")
                    else:
                        row.append("-")
                table_data.append(row)
    
    df_table = pd.DataFrame(table_data, columns=["Station", "NEE_U50", "ET_U50"])
    
    # Save LaTeX table
    latex_str = df_table.to_latex(index=False, escape=False)
    output_latex = os.path.join(DIR_FIG, "ace_winter_summer_crops", "table_slopes_correlations.tex")
    os.makedirs(os.path.dirname(output_latex), exist_ok=True)
    with open(output_latex, "w") as f:
        f.write(latex_str)
    print(f"LaTeX table saved to: {output_latex}")
    
    # Save CSV table
    output_csv_table = os.path.join(DIR_FIG, "ace_winter_summer_crops", "table_slopes_correlations.csv")
    df_table.to_csv(output_csv_table, index=False)
    print(f"Table saved to: {output_csv_table}")