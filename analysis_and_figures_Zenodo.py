import numpy as np
import pandas as pd
# import glob
import datetime
import matplotlib.pyplot as plt
# import pytz
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'sans-serif'
import os
from patsy import bs, dmatrix
import statsmodels.formula.api as smf
from cmcrameri import cm
from matplotlib.lines import Line2D

#%% Define directories, sites, columns to take when reading files, etc.
stations = ['Dornburg_AF','Dornburg_MC','Forst_AF','Forst_MC','Mariensee_AF','Mariensee_MC',
        'Wendhausen_AF','Wendhausen_MC']
sites = ['Dornburg','Forst','Mariensee','Wendhausen']
project_dir = os.path.dirname(os.path.abspath(__file__))
dir_fig = r"DIR_NAME" # Replace with the actual directory where you want to save figures
dir_flux_all = r"DIR_NAME" # Replace with the actual directory where the original flux data is stored
dir_flux = os.path.join(project_dir, "data_for_paper")
dir_spei = r"DIR_NAME" # Replace with the actual directory where SPEI data is stored
dir_meteo = r"DIR_NAME" # Replace with the actual directory where meteorological data is stored
dir_ppt = r"DIR_NAME" # Replace with the actual directory where precipitation data is stored
columns_list = [
    "Year","DoY","Hour","Tair","Rg","NEE_U2.5_f_filled_xgb","NEE_U50_f_filled_xgb","NEE_U97.5_f_filled_xgb",
    "LE_U2.5_f_filled_xgb","LE_U50_f_filled_xgb","LE_U97.5_f_filled_xgb",
    "H_U2.5_f_filled_xgb","H_U50_f_filled_xgb","H_U97.5_f_filled_xgb",
    "NEE_U2.5_f.QC_gp","NEE_U50_f.QC_gp","NEE_U97.5_f.QC_gp","LE_U2.5_f.QC_gp",
    "LE_U50_f.QC_gp","LE_U97.5_f.QC_gp",
    "H_U2.5_f.QC_gp","H_U50_f.QC_gp","H_U97.5_f.QC_gp",
    "GPP_NT_U2.5","GPP_NT_U50","GPP_NT_U97.5",
    "Reco_NT_U2.5","Reco_NT_U50","Reco_NT_U97.5",
    "GPP_DT_U2.5","GPP_DT_U50","GPP_DT_U97.5",
    "Reco_DT_U2.5","Reco_DT_U50","Reco_DT_U97.5","Ustar"]

#%% Create dictionary with harvest dates and crops, for all sites.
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

#%% Functions.
def import_data_gapfilled_all(filedir,cols,filemeteo,tini):
    
    df = pd.read_csv(filedir,header=0,sep=',',index_col="Time", keep_date_col=True)
    df.index = pd.to_datetime(df.index)
    
    df_meteo = pd.read_csv(filemeteo,header=0,sep=',',index_col="Time", keep_date_col=True)
    df_meteo.index = pd.to_datetime(df_meteo.index)
    df_meteo = df_meteo[["NR_Wm2","RH","VPD","G","PAR","wind_speed","wind_dir",
                         "SW_down.qflag_filled","Airtemp.qflag_filled","RH.qflag_filled","VPD.qflag_filled",
                         "NR_Wm2.qflag_filled","G.qflag_filled","wind_speed.qflag_filled",
                         "wind_dir.qflag_filled"]]
    df_meteo.rename(columns={'NR_Wm2':'Rn','wind_speed':'WS','wind_dir':'WD',
                             'SW_down.qflag_filled':'SW_down_QC',
                             'Airtemp.qflag_filled':'Airtemp_QC',
                             'RH.qflag_filled':'RH_QC',
                             'VPD.qflag_filled':'VPD_QC',
                             'NR_Wm2.qflag_filled':'NR_Wm2_QC',
                             'G.qflag_filled':'G_QC',
                             'wind_speed.qflag_filled':'wind_speed_QC',
                             'wind_dir.qflag_filled':'wind_dir_QC'},inplace=True)

    df["daytime"] = np.where(df['Rg'] >= 10.0, 1, 0)
    # df["GPP"][df["GPP"]<0.0] = 0.0
    
    try:
        df = df[cols]
        df.rename(columns={'NEE_U2.5_f_filled_xgb':'NEE_U2.5',
                       'NEE_U50_f_filled_xgb':'NEE_U50',
                       'NEE_U97.5_f_filled_xgb':'NEE_U97.5',
                       'LE_U2.5_f_filled_xgb':'LE_U2.5',
                       'LE_U50_f_filled_xgb':'LE_U50',
                       'LE_U97.5_f_filled_xgb':'LE_U97.5',
                       'H_U2.5_f_filled_xgb':'H_U2.5',
                       'H_U50_f_filled_xgb':'H_U50',
                       'H_U97.5_f_filled_xgb':'H_U97.5'},inplace=True)
    except:
        cols = [
            "Year","DoY","Hour","Tair","Rg","NEE_U2.5_f_filled_xgb","NEE_U50_f_filled_xgb","NEE_U85_f_filled_xgb",
            "LE_U2.5_f_filled_xgb","LE_U50_f_filled_xgb","LE_U97.5_f_filled_xgb",
            "H_U2.5_f_filled_xgb","H_U50_f_filled_xgb","H_U97.5_f_filled_xgb",
            "NEE_U2.5_f.QC_gp","NEE_U50_f.QC_gp","NEE_U85_f.QC_gp","LE_U2.5_f.QC_gp",
            "LE_U50_f.QC_gp","LE_U97.5_f.QC_gp",
            "H_U2.5_f.QC_gp","H_U50_f.QC_gp","H_U97.5_f.QC_gp",
            "GPP_NT_U2.5","GPP_NT_U50","GPP_NT_U85",
            "Reco_NT_U2.5","Reco_NT_U50","Reco_NT_U85",
            "GPP_DT_U2.5","GPP_DT_U50","GPP_DT_U85",
            "Reco_DT_U2.5","Reco_DT_U50","Reco_DT_U85","Ustar"]
        df = df[cols]
        df.rename(columns={'NEE_U2.5_f_filled_xgb':'NEE_U2.5',
                       'NEE_U50_f_filled_xgb':'NEE_U50',
                       'NEE_U85_f_filled_xgb':'NEE_U85',
                       'LE_U2.5_f_filled_xgb':'LE_U2.5',
                       'LE_U50_f_filled_xgb':'LE_U50',
                       'LE_U97.5_f_filled_xgb':'LE_U97.5',
                       'H_U2.5_f_filled_xgb':'H_U2.5',
                       'H_U50_f_filled_xgb':'H_U50',
                       'H_U97.5_f_filled_xgb':'H_U97.5'},inplace=True)

    # Assign QC flags to GPP and Reco. Same as for NEE. DON'T KNOW WHY IT WAS DONE
    #df["GPP.QC"] = df["NEE.QC_gp"]
    #df["Reco.QC"] = df["NEE.QC_gp"]

    df.replace(-9999,np.nan,inplace=True)
    
    # Correct GPP and Reco for values that are negative. It should not be below 0.
    for col in df.columns:
        if col.startswith('GPP') or col.startswith('Reco'):
            df[col][df[col] < 0.0] = 0.0
    
    # Calculate ET from LE.
    df["lhvap"] = (2.501-0.00237*df["Tair"])*1e+6
    for col in df.columns:
        if col.startswith("LE_") and col.find('QC_gp') == -1:
            et_col = col.replace("LE_", "ET_")
            df[et_col] = df[col] * 1800 / df["lhvap"]
            df[et_col][df[et_col] < 0.0] = 0.0

    # Cut data from 01-10-2019 until 30-09-2024. AGREE ON THIS LATER!
    # df = df.loc[pd.to_datetime('2019-10-01 00:00'):pd.to_datetime('2024-09-30 23:30')] 
    df = df.loc[:pd.to_datetime('2024-09-30 23:30')] 

    df_meteo = df_meteo.loc[tini:]
    df = pd.concat([df, df_meteo], axis=1)

    return df

# def calculate_ndvi(filedir):

#     df = pd.read_csv(filedir,header=0,sep=',',index_col="Time", keep_date_col=True)
#     df.index = pd.to_datetime(df.index,format='mixed',dayfirst=True)

def import_data_gapfilled_reduced(filedir):
    
    df = pd.read_csv(filedir,header=0,sep=',',index_col="Time", keep_date_col=True)
    df.index = pd.to_datetime(df.index,format='mixed',dayfirst=True)
    
    return df

#%% (Older) figure 1 in paper: multiannual sums of NEE and ET, with uncertainty.
fig, ax = plt.subplots(4, 2, figsize=(14, 16))
for i, site in enumerate(sites):
    df_af = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_AF.csv"))
    df_mc = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_MC.csv"))

    # Align dataframes to start from the later of the two start dates
    start_date = max(df_af.index.min(), df_mc.index.min())
    df_af = df_af.loc[start_date:]
    df_mc = df_mc.loc[start_date:]
    
    # if site=='Dornburg':
    #     df_af = df_af.loc[(df_af.index < pd.Timestamp("2021-01-01 00:00")) | (df_af.index >= pd.Timestamp("2022-01-01 00:00"))]
    # elif site=='Wendhausen':
    #     df_af = df_af.loc[(df_af.index < pd.Timestamp("2020-01-01 00:00")) | (df_af.index >= pd.Timestamp("2021-03-01 00:00"))]
        
    # df_af = df_af.dropna()
    # Calculate cumulative sums and standard deviations for NEE and ET
    # Cumulative sums for AF
    cumsum_nee_af = df_af[["NEE_U2.5", "NEE_U50", "NEE_U97.5"]].mean(axis=1).cumsum()*1800*1e-6*12
    cumsum_et_af = df_af[["ET_U2.5", "ET_U50", "ET_U97.5"]].mean(axis=1).cumsum()

    # Cumulative sums for MC
    nee_cols_mc = ["NEE_U2.5", "NEE_U50", "NEE_U97.5"] if "NEE_U97.5" in df_mc.columns else ["NEE_U2.5", "NEE_U50", "NEE_U85"]
    et_cols_mc = ["ET_U2.5", "ET_U50", "ET_U97.5"] if "ET_U97.5" in df_mc.columns else ["ET_U2.5", "ET_U50", "ET_U85"]

    cumsum_nee_mc = df_mc[nee_cols_mc].mean(axis=1).cumsum()*1800*1e-6*12
    cumsum_et_mc = df_mc[et_cols_mc].mean(axis=1).cumsum()

    # Set common x-axis limits for all sites (2019 to 2024)
    x_min = pd.Timestamp("2019-01-01")
    x_max = pd.Timestamp("2024-12-31")

    # Plot NEE
    ax[i, 0].plot(cumsum_nee_af.index, cumsum_nee_af.values, label='AF', color='blue')
    ax[i, 0].plot(cumsum_nee_mc.index, cumsum_nee_mc.values, label='MC', color='orange')
    ax[i, 0].fill_between(df_af.index, 
                            cumsum_nee_af - df_af[["NEE_U2.5", "NEE_U50", "NEE_U97.5"]].std(axis=1).cumsum()*1800*1e-6*12,
                            cumsum_nee_af + df_af[["NEE_U2.5", "NEE_U50", "NEE_U97.5"]].std(axis=1).cumsum()*1800*1e-6*12,
                            color='blue', alpha=0.2)
    ax[i, 0].fill_between(df_mc.index,
                            cumsum_nee_mc - df_mc[nee_cols_mc].std(axis=1).cumsum()*1800*1e-6*12,
                            cumsum_nee_mc + df_mc[nee_cols_mc].std(axis=1).cumsum()*1800*1e-6*12,
                            color='orange', alpha=0.2)
    ax[i, 0].set_xlim(x_min, x_max)
    ax[i, 0].set_ylabel(f'{site}\n\nNEE (g C m$^{-2}$)', fontsize=17)
    ax[i, 0].tick_params(axis='both', labelsize=17)
    ax[i, 0].axhline(y=0, color='black', linestyle='--', linewidth=2)
    if i < len(sites) - 1:
        ax[i, 0].set_xticklabels([])  # Remove x-axis labels for all but the last row

    # Plot ET
    ax[i, 1].plot(cumsum_et_af.index, cumsum_et_af.values, label='AF', color='blue')
    ax[i, 1].plot(cumsum_et_mc.index, cumsum_et_mc.values, label='OC/OG', color='orange')
    ax[i, 1].fill_between(df_af.index, 
                            cumsum_et_af - df_af[["ET_U2.5", "ET_U50", "ET_U97.5"]].std(axis=1).cumsum(),
                            cumsum_et_af + df_af[["ET_U2.5", "ET_U50", "ET_U97.5"]].std(axis=1).cumsum(),
                            color='blue', alpha=0.2)
    ax[i, 1].fill_between(df_mc.index,
                            cumsum_et_mc - df_mc[et_cols_mc].std(axis=1).cumsum(),
                            cumsum_et_mc + df_mc[et_cols_mc].std(axis=1).cumsum(),
                            color='orange', alpha=0.2)
    ax[i, 1].set_xlim(x_min, x_max)
    ax[i, 1].set_ylim(0, 3000)
    ax[i, 1].set_ylabel('\nET (mm)', fontsize=17)
    ax[i, 1].tick_params(axis='both', labelsize=17)
    # ax[i, 1].legend()
    if i < len(sites) - 1:
        ax[i, 1].set_xticklabels([])  # Remove x-axis labels for all but the last row

handles, labels = ax[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='center right', bbox_to_anchor=(1.1, 0.5), fontsize=17, frameon=True)
fig.tight_layout()
fig.savefig(os.path.join(dir_fig, 'f01.png'), bbox_inches='tight')
plt.close(fig)

#%% Figure 2. Cumulative sums per year to separate effect of different crops, for NEE.
# 4 rows, each corresponding to a site, and the sums are presented from beginning of year
# in October 1st until end of the year in September 30th. This way the plot is more clear.
from cmcrameri import cm
cb_cmap = cm.batlow(np.linspace(0, 1, 5))
colors = [cb_cmap[i] for i in range(5)]

# dictionary to store names of variables to be used in the cumulative sums, due to the 
# change in Wendhausen MC (last percentile being 85, not 97.5)
variables = [
    {'type': 'AF', 'cols': ['NEE_U2.5', 'NEE_U50', 'NEE_U97.5']},
    {'type': 'MC', 'cols': ['NEE_U2.5', 'NEE_U50', 'NEE_U97.5']},
    {'type': 'Wendhausen_MC', 'cols': ['NEE_U2.5', 'NEE_U50', 'NEE_U85']}
]

factor_nee = 1800 * 1e-6 * 12  # umol CO2 m-2 s-1 (30 min) -> g C m-2
nee_annual_rows = []

excluded_years_by_site = {
    "Wendhausen": {2020},
    "Dornburg": {2021}
}

def skip_year_for_site(site, year_label):
    # Do not skip 2019 by default; only skip years explicitly listed per site
    return (year_label in excluded_years_by_site.get(site, set()))

#%% Figure 1, 1a and 1b, and 2. Cumulative sums per year to separate effect of different crops, 
# for NEE (Fig. 1), for GPP (Fig. 1a, Supplement) and Reco (Fig. 1b, Supplement), and for ET (Fig. 2).
variables = [
    {'name': 'NEE', 'cols': ['NEE_U2.5', 'NEE_U50', 'NEE_U97.5'], 'ylabel': 'Cumulative NEE (g C m$^{-2}$)', 
     'ylim': (-750, 650), 'filename': 'f02_NEE.png', 'factor': 1800 * 1e-6 * 12},
    {'name': 'GPP', 'cols_nt': ['GPP_NT_U2.5', 'GPP_NT_U50', 'GPP_NT_U97.5'],
                    'cols_dt': ['GPP_DT_U2.5', 'GPP_DT_U50', 'GPP_DT_U97.5'], 'ylabel': 'Cumulative GPP (g C m$^{-2}$)', 
                    'ylim': (0, 2700), 'filename': 'f02a_GPP.png', 'factor': 1800 * 1e-6 * 12},
    {'name': 'Reco', 'cols_nt': ['Reco_NT_U2.5', 'Reco_NT_U50', 'Reco_NT_U97.5'], 
                    'cols_dt': ['Reco_DT_U2.5', 'Reco_DT_U50', 'Reco_DT_U97.5'], 'ylabel': 'Cumulative Reco (g C m$^{-2}$)', 
                    'ylim': (0, 2900), 'filename': 'f02b_Reco.png', 'factor': 1800 * 1e-6 * 12},
    {'name': 'ET', 'cols': ['ET_U2.5', 'ET_U50', 'ET_U97.5'], 'ylabel': 'Cumulative ET (mm)', 
     'ylim': (0, 850), 'filename': 'f03_ET.png', 'factor': 1}
]

letters = ['(a)', '(c)', '(e)', '(g)']
for var_dict in variables:
    var_name = var_dict['name']
    if var_name=='GPP' or var_name=='Reco':
        var_cols_nt_af = var_dict['cols_nt']
        var_cols_dt_af = var_dict['cols_dt']
        var_cols_nt_mc = var_dict['cols_nt']
        var_cols_dt_mc = var_dict['cols_dt']
    else:
        var_cols_af = var_dict['cols']
        var_cols_mc = var_dict['cols']
    ylabel = var_dict['ylabel']
    ylim = var_dict['ylim']
    filename = var_dict['filename']
    factor = var_dict['factor']
    
    fig = plt.figure(figsize=(21, 12))
    gs = fig.add_gridspec(4, 2, width_ratios=[6.1, 1.0], wspace=0.15, hspace=0.1)
    ax = [fig.add_subplot(gs[i, 0]) for i in range(4)]
    ax_bar = [fig.add_subplot(gs[i, 1]) for i in range(4)]
    
    for i, site in enumerate(sites):
        df_af = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_AF.csv"))
        df_mc = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_MC.csv"))

        # Align dataframes to start from the later of the two start dates
        start_date = max(df_af.index.min(), df_mc.index.min())
        end_date = min(df_af.index.max(), df_mc.index.max())
        df_af = df_af.loc[start_date:end_date]
        df_mc = df_mc.loc[start_date:end_date]

        # For Wendhausen MC, adjust variable columns
        if site == "Wendhausen" and var_name != 'ET':
            if var_name=='NEE':
                var_cols_mc = ["NEE_U2.5", "NEE_U50", "NEE_U85"]
            elif var_name=='GPP':
                var_cols_nt_mc = ["GPP_NT_U2.5", "GPP_NT_U50", "GPP_NT_U85"]
                var_cols_dt_mc = ["GPP_DT_U2.5", "GPP_DT_U50", "GPP_DT_U85"]
            elif var_name=='Reco':
                var_cols_nt_mc = ["Reco_NT_U2.5", "Reco_NT_U50", "Reco_NT_U85"]
                var_cols_dt_mc = ["Reco_DT_U2.5", "Reco_DT_U50", "Reco_DT_U85"]
    
        # Cumulative sums for AF and MC
        if var_name == 'NEE' or var_name == 'ET':
            cumsum_af = df_af[var_cols_af].cumsum().mean(axis=1).dropna() * factor
            std_af = df_af[var_cols_af].cumsum().std(axis=1).dropna() * factor
            cumsum_mc = df_mc[var_cols_mc].cumsum().mean(axis=1).dropna() * factor
            std_mc = df_mc[var_cols_mc].cumsum().std(axis=1).dropna() * factor
            bar_data = [
                ('AF', cumsum_af[len(cumsum_af)-1], std_af[len(std_af)-1]),
                ('OC/OG', cumsum_mc[len(cumsum_mc)-1], std_mc[len(std_mc)-1]),
            ]
        if var_name == 'NEE':
            print(cumsum_af[len(cumsum_af)-1])
            print(cumsum_mc[len(cumsum_mc)-1])
        
        elif var_name == 'GPP' or var_name == 'Reco':
            cumsum_af_nt = df_af[var_cols_nt_af].cumsum().mean(axis=1).dropna() * factor
            cumsum_af_dt = df_af[var_cols_dt_af].cumsum().mean(axis=1).dropna() * factor
            std_af_nt = df_af[var_cols_nt_af].cumsum().std(axis=1).dropna() * factor
            std_af_dt = df_af[var_cols_dt_af].cumsum().std(axis=1).dropna() * factor
            cumsum_mc_nt = df_mc[var_cols_nt_mc].cumsum().mean(axis=1).dropna() * factor
            cumsum_mc_dt = df_mc[var_cols_dt_mc].cumsum().mean(axis=1).dropna() * factor
            std_mc_nt = df_mc[var_cols_nt_mc].cumsum().std(axis=1).dropna() * factor
            std_mc_dt = df_mc[var_cols_dt_mc].cumsum().std(axis=1).dropna() * factor
            bar_data = [
                ('AF NT', cumsum_af_nt[len(cumsum_af_nt)-1], std_af_nt[len(std_af_nt)-1]),
                ('AF DT', cumsum_af_dt[len(cumsum_af_dt)-1], std_af_dt[len(std_af_dt)-1]),
                ('OC/OG NT', cumsum_mc_nt[len(cumsum_mc_nt)-1], std_mc_nt[len(std_mc_nt)-1]),
                ('OC/OG DT', cumsum_mc_dt[len(cumsum_mc_dt)-1], std_mc_dt[len(std_mc_dt)-1]),
            ]

        # Handle partial year 2019
        start_date_2019 = df_af.index.min()
        end_date_2019 = pd.Timestamp("2019-09-30 23:30")

        if (not skip_year_for_site(site, 2019)) and (start_date_2019 <= end_date_2019):
            df_af_2019 = df_af[(df_af.index >= start_date_2019) & (df_af.index <= end_date_2019)]
            df_mc_2019 = df_mc[(df_mc.index >= start_date_2019) & (df_mc.index <= end_date_2019)]
            
            if len(df_af_2019) > 0 and len(df_mc_2019) > 0:
                
                if var_name=='GPP' or var_name=='Reco':
                    cumsum_af_nt = df_af_2019[var_cols_nt_af].cumsum().mean(axis=1).dropna() * factor
                    cumsum_af_dt = df_af_2019[var_cols_dt_af].cumsum().mean(axis=1).dropna() * factor
                    std_af_nt = df_af_2019[var_cols_nt_af].cumsum().std(axis=1).dropna() * factor
                    std_af_dt = df_af_2019[var_cols_dt_af].cumsum().std(axis=1).dropna() * factor
                    cumsum_mc_nt = df_mc_2019[var_cols_nt_mc].cumsum().mean(axis=1).dropna() * factor
                    cumsum_mc_dt = df_mc_2019[var_cols_dt_mc].cumsum().mean(axis=1).dropna() * factor
                    std_mc_nt = df_mc_2019[var_cols_nt_mc].cumsum().std(axis=1).dropna() * factor
                    std_mc_dt = df_mc_2019[var_cols_dt_mc].cumsum().std(axis=1).dropna() * factor
                    ax[i].plot(cumsum_af_nt.index, cumsum_af_nt.values, label='AF NT', color='#0173B2', linestyle='-', linewidth=2, alpha=0.8)
                    ax[i].plot(cumsum_mc_nt.index, cumsum_mc_nt.values, label='OC/OG NT', color='#DE8F05', linestyle='--', linewidth=2, alpha=0.8)
                    ax[i].fill_between(cumsum_af_nt.index,
                                        cumsum_af_nt - std_af_nt, cumsum_af_nt +  std_af_nt,
                                        color='#0173B2', alpha=0.2)
                    ax[i].fill_between(cumsum_mc_nt.index,
                                        cumsum_mc_nt - std_mc_nt, cumsum_mc_nt + std_mc_nt,
                                        color='#DE8F05', alpha=0.2)
                    ax[i].plot(cumsum_af_dt.index, cumsum_af_dt.values, label='AF DT', color='#029E73', linestyle='-', linewidth=2, alpha=0.8)
                    ax[i].plot(cumsum_mc_dt.index, cumsum_mc_dt.values, label='OC/OG DT', color='#CC78BC', linestyle='--', linewidth=2, alpha=0.8)
                    ax[i].fill_between(cumsum_af_dt.index,
                                        cumsum_af_dt - std_af_dt, cumsum_af_dt + std_af_dt,
                                        color='#029E73', alpha=0.2)
                    ax[i].fill_between(cumsum_mc_dt.index,
                                        cumsum_mc_dt - std_mc_dt, cumsum_mc_dt + std_mc_dt,
                                        color='#CC78BC', alpha=0.2)
                else:
                    cumsum_af = df_af_2019[var_cols_af].cumsum().mean(axis=1).dropna() * factor
                    std_af = df_af_2019[var_cols_af].cumsum().std(axis=1).dropna() * factor
                    cumsum_mc = df_mc_2019[var_cols_mc].cumsum().mean(axis=1).dropna() * factor
                    std_mc = df_mc_2019[var_cols_mc].cumsum().std(axis=1).dropna() * factor
                    ax[i].plot(cumsum_af.index, cumsum_af.values, label='AF', color='blue', linestyle='-', linewidth=2, alpha=0.8)
                    ax[i].plot(cumsum_mc.index, cumsum_mc.values, label='OC/OG', color='orange', linestyle='--', linewidth=2, alpha=0.8)
                    ax[i].fill_between(cumsum_af.index,
                                        cumsum_af - std_af, cumsum_af + std_af,
                                        color='blue', alpha=0.2)
                    ax[i].fill_between(cumsum_mc.index,
                                        cumsum_mc - std_mc, cumsum_mc + std_mc,
                                        color='orange', alpha=0.2)
    
        for year in range(2019, 2024):
            if skip_year_for_site(site, year + 1):
                continue

            start_date = pd.Timestamp(f"{year}-10-01")
            end_date = pd.Timestamp(f"{year+1}-09-30 23:30")
            
            df_af_year = df_af[(df_af.index >= start_date) & (df_af.index <= end_date)]
            df_mc_year = df_mc[(df_mc.index >= start_date) & (df_mc.index <= end_date)]
            
            if len(df_af_year) == 0 or len(df_mc_year) == 0:
                continue
            
            if var_name=='GPP' or var_name=='Reco':
                cumsum_af_nt = df_af_year[var_cols_nt_af].cumsum().mean(axis=1).dropna() * factor
                cumsum_af_dt = df_af_year[var_cols_dt_af].cumsum().mean(axis=1).dropna() * factor
                std_af_nt = df_af_year[var_cols_nt_af].cumsum().std(axis=1).dropna() * factor
                std_af_dt = df_af_year[var_cols_dt_af].cumsum().std(axis=1).dropna() * factor
                cumsum_mc_nt = df_mc_year[var_cols_nt_mc].cumsum().mean(axis=1).dropna() * factor
                cumsum_mc_dt = df_mc_year[var_cols_dt_mc].cumsum().mean(axis=1).dropna() * factor
                std_mc_nt = df_mc_year[var_cols_nt_mc].cumsum().std(axis=1).dropna() * factor
                std_mc_dt = df_mc_year[var_cols_dt_mc].cumsum().std(axis=1).dropna() * factor
                ax[i].plot(cumsum_af_nt.index, cumsum_af_nt.values, label='AF NT', color='#0173B2', linestyle='-', linewidth=2, alpha=0.8)
                ax[i].plot(cumsum_mc_nt.index, cumsum_mc_nt.values, label='OC/OG NT', color='#DE8F05', linestyle='--', linewidth=2, alpha=0.8)
                ax[i].fill_between(cumsum_af_nt.index,
                                    cumsum_af_nt - std_af_nt, cumsum_af_nt + std_af_nt,
                                    color='#0173B2', alpha=0.2)
                ax[i].fill_between(cumsum_mc_nt.index,
                                    cumsum_mc_nt - std_mc_nt, cumsum_mc_nt + std_mc_nt,
                                    color='#DE8F05', alpha=0.2)
                
                ax[i].plot(cumsum_af_dt.index, cumsum_af_dt.values, label='AF DT', color='#029E73', linestyle='-', linewidth=2, alpha=0.8)
                ax[i].plot(cumsum_mc_dt.index, cumsum_mc_dt.values, label='OC/OG DT', color='#CC78BC', linestyle='--', linewidth=2, alpha=0.8)
                ax[i].fill_between(cumsum_af_dt.index,
                                    cumsum_af_dt - std_af_dt, cumsum_af_dt + std_af_dt,
                                    color='#029E73', alpha=0.2)
                ax[i].fill_between(cumsum_mc_dt.index, 
                                    cumsum_mc_dt - std_mc_dt, cumsum_mc_dt + std_mc_dt,
                                    color='#CC78BC', alpha=0.2)
            else:
                cumsum_af = df_af_year[var_cols_af].cumsum().mean(axis=1).dropna() * factor
                std_af = df_af_year[var_cols_af].cumsum().std(axis=1).dropna() * factor
                cumsum_mc = df_mc_year[var_cols_mc].cumsum().mean(axis=1).dropna() * factor
                std_mc = df_mc_year[var_cols_mc].cumsum().std(axis=1).dropna() * factor

                ax[i].plot(cumsum_af.index, cumsum_af.values, label='AF', color='blue', linestyle='-', linewidth=2, alpha=0.8)
                ax[i].plot(cumsum_mc.index, cumsum_mc.values, label='OC/OG', color='orange', linestyle='--', linewidth=2, alpha=0.8)
                ax[i].fill_between(cumsum_af.index,
                                    cumsum_af - std_af, cumsum_af + std_af,
                                    color='blue', alpha=0.2)
                ax[i].fill_between(cumsum_mc.index,
                                    cumsum_mc - std_mc, cumsum_mc + std_mc,
                                    color='orange', alpha=0.2)
                
        # Add shaded areas for crops
        if site != "Mariensee":
            for crop_idx, (crop_start, crop_end) in enumerate(zip(dict_crops[site]['start'], dict_crops[site]['end'])):
                if crop_start.year == 2019:
                    crop_start = max(crop_start, pd.Timestamp("2019-05-01"))
                ax[i].axvspan(crop_start, crop_end, color='grey', alpha=0.3)
                
                mid_date = crop_start + (crop_end - crop_start) / 2
                crop_name = dict_crops[site]['crop'][crop_idx]
                if crop_start.year == 2019:
                    if site == 'Dornburg':
                        crop_name = 'summer\nbarley'
                        mid_date = pd.to_datetime('2019-07-15 00:00')
                    if site == 'Forst':
                        crop_name = 'summer\nbarley'
                        mid_date = pd.to_datetime('2019-07-15 00:00')
                    ax[i].text(mid_date, ylim[1] * 0.8, crop_name, 
                          rotation=0, ha='center', va='top', fontsize=15, style='italic')
                else:
                    ax[i].text(mid_date, ylim[1] * 0.9, crop_name, 
                          rotation=0, ha='center', va='top', fontsize=15, style='italic')
        else:
            harvest_dates = [pd.Timestamp("2019-06-23"), pd.Timestamp("2020-06-19"), pd.Timestamp("2021-08-16")]
            for date in harvest_dates:
                ax[i].axvline(x=date, color='grey', linestyle='--', linewidth=2)

        if var_name!='ET':
            ax[i].axhline(y=0, color='black', linestyle='--', linewidth=2)
        ax[i].set_ylabel(f'{site}', fontsize=16)
        ax[i].set_ylim(ylim)
        if var_name=='NEE':
            ax[i].text(pd.Timestamp("2019-05-10"), 520, letters[i], fontsize=16)
        else:
            ax[i].text(pd.Timestamp("2019-05-10"), ylim[1]*0.9, letters[i], fontsize=16)
        
        xticks = []
        xticklabels = []
        for year in range(2019, 2024):
            xticks.append(pd.Timestamp(f"{year}-10-01"))
            xticklabels.append(f"1 Oct {year}")
            if year < 2024:
                xticks.append(pd.Timestamp(f"{year+1}-04-01"))
                xticklabels.append(f"1 Apr {year+1}")
        
        ax[i].set_xticks(xticks)
        ax[i].set_xticklabels(xticklabels, ha='center')
        # Handle partial 2019: if no data before Oct 2019, start x-axis at 1 Oct 2019
        try:
            from matplotlib import dates as mdates
            cur_xlim = ax[i].get_xlim()
            # convert to datetime
            xmin_dt = mdates.num2date(cur_xlim[0]).replace(tzinfo=None)
            if xmin_dt <= pd.Timestamp("2019-09-30"):
                start_xlim = pd.Timestamp("2019-05-01")
            else:
                start_xlim = pd.Timestamp("2019-10-01")
        except Exception:
            start_xlim = pd.Timestamp("2019-05-01")
        ax[i].set_xlim(start_xlim, pd.Timestamp("2024-10-31"))

        if i < len(sites) - 1:
            ax[i].set_xticklabels([])
        ax[i].tick_params(axis='both', labelsize=16)
        ax[i].tick_params(axis='x', labelsize=14)

        # Summary bar plot to the right of each subplot
        labels_bar = [b[0] for b in bar_data]
        values_bar = [b[1] for b in bar_data]
        errors_bar = [0 if np.isnan(b[2]) else b[2] for b in bar_data]
        colors_bar = ['#0173B2', '#DE8F05', '#029E73', '#CC78BC'] if var_name in ('GPP', 'Reco') else ['blue', 'orange']
        ax_bar[i].bar(range(len(values_bar)), values_bar, yerr=errors_bar, capsize=2,
                      color=colors_bar[:len(values_bar)], alpha=0.85, edgecolor='none')
        ax_bar[i].set_xticks(range(len(values_bar)))
        # Show xlabels only for the last row; make AF/OC/OG labels bigger when only two bars
        if i < len(sites) - 1:
            ax_bar[i].set_xticklabels([])
        else:
            fontsize_bar = 15 if len(values_bar) == 2 else 16
            ax_bar[i].set_xticklabels(labels_bar, fontsize=fontsize_bar)

        # Show y ticks and labels (frame) for bar plots and increase y tick label size
        ax_bar[i].tick_params(axis='y', left=True, labelleft=True, labelsize=14)
        ax_bar[i].spines['top'].set_visible(True)
        ax_bar[i].spines['right'].set_visible(True)
        ax_bar[i].spines['left'].set_visible(True)
        ax_bar[i].spines['bottom'].set_visible(True)
        
        # Add horizontal dashed line at 0 for Mariensee and Wendhausen
        if site in ('Mariensee', 'Wendhausen') and var_name == 'NEE':
            ax_bar[i].axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.7)
        
        # Add letter to bar plot (e, f, g, h)
        bar_letters = ['(b)', '(d)', '(f)', '(h)']
        ax_bar[i].text(0.95, 0.05, bar_letters[i], transform=ax_bar[i].transAxes,
                       fontsize=16, ha='right', va='bottom')

    # place x-label centered at the left, below the last subplot
    # coordinates are figure-relative: x near left, y near bottom
    fig.text(0.43, 0.05, 'Date (dd mm yyyy)', fontsize=16, ha='center')
    # place ylabel centered at the left, slightly above the x-label
    # fig.supxlabel('Date (dd mm yyyy)', fontsize=15, ha='center')
    fig.supylabel(ylabel, x=0.065, fontsize=16, ha='center')

    handles, labels = ax[0].get_legend_handles_labels()
    if var_name=='GPP' or var_name=='Reco':
        handles = handles[:4]
        labels = labels[:4]
    else:
        handles = handles[:2]
        labels = labels[:2]
    fig.legend(handles, labels, loc='center left', bbox_to_anchor=(0.975, 0.5), fontsize=16)

    fig.subplots_adjust(right=0.975)
    fig.tight_layout()
    fig.savefig(os.path.join(dir_fig, filename), bbox_inches='tight')
    plt.close(fig)

#%% Save table with NEE sums per year for AF and MC, to be used in the paper.
variables = [
    {'name': 'NEE', 'cols': ['NEE_U2.5', 'NEE_U50', 'NEE_U97.5'], 'ylabel': 'Cumulative NEE (g C m$^{-2}$)', 
     'ylim': (-750, 650), 'filename': 'f02_NEE.png', 'factor': 1800 * 1e-6 * 12},
    {'name': 'ET', 'cols': ['ET_U2.5', 'ET_U50', 'ET_U97.5'], 'ylabel': 'Cumulative ET (mm)', 
     'ylim': (0, 850), 'filename': 'f03_ET.png', 'factor': 1}
]
nee_et_annual_rows = []
var_cols_nee = variables[0]['cols']
var_cols_mc = variables[0]['cols']
var_cols_et = variables[1]['cols']
ylabel = var_dict['ylabel']
ylim = var_dict['ylim']
factor = var_dict['factor']

for i, site in enumerate(sites):
    df_af = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_AF.csv"))
    df_mc = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_MC.csv"))

    # Align dataframes to start from the later of the two start dates
    start_date = max(df_af.index.min(), df_mc.index.min())
    end_date = min(df_af.index.max(), df_mc.index.max())
    df_af = df_af.loc[start_date:end_date]
    df_mc = df_mc.loc[start_date:end_date]

    # For Wendhausen MC, adjust variable columns
    if site == "Wendhausen" and var_name != 'ET':
        if var_name=='NEE':
            var_cols_mc = ["NEE_U2.5", "NEE_U50", "NEE_U85"]
        
    # Cumulative sums for AF and MC
    cumsum_nee_af = df_af[var_cols_nee].cumsum().mean(axis=1).dropna().iloc[-1] * factor
    std_nee_af = df_af[var_cols_nee].cumsum().std(axis=1).dropna().iloc[-1] * factor
    cumsum_nee_mc = df_mc[var_cols_mc].cumsum().mean(axis=1).dropna().iloc[-1] * factor
    std_nee_mc = df_mc[var_cols_mc].cumsum().std(axis=1).dropna().iloc[-1] * factor
    cumsum_et_af = df_af[var_cols_et].cumsum().mean(axis=1).dropna().iloc[-1]
    std_et_af = df_af[var_cols_et].cumsum().std(axis=1).dropna().iloc[-1]
    cumsum_et_mc = df_mc[var_cols_et].cumsum().mean(axis=1).dropna().iloc[-1]
    std_et_mc = df_mc[var_cols_et].cumsum().std(axis=1).dropna().iloc[-1]

    # add first the multiannual sums
    nee_et_annual_rows.append({
        'Site': site,
        'Management': 'AF',
        'Year': 'Multiannual',
        'Start_used': start_date,
        'End_used': end_date,
        'NEE_sum_gC_m-2': cumsum_nee_af,
        'NEE_sum_sd_gC_m-2': std_nee_af,
        'ET_sum_mm': cumsum_et_af,
        'ET_sum_sd_mm': std_et_af,
    })
    nee_et_annual_rows.append({
        'Site': site,
        'Management': 'MC',
        'Year': 'Multiannual',
        'Start_used': start_date,
        'End_used': end_date,
        'NEE_sum_gC_m-2': cumsum_nee_mc,
        'NEE_sum_sd_gC_m-2': std_nee_mc,
        'ET_sum_mm': cumsum_et_mc,
        'ET_sum_sd_mm': std_et_mc,
    })

    # Handle partial year 2019
    start_date_2019 = df_af.index.min()
    end_date_2019 = pd.Timestamp("2019-09-30 23:30")

    if (not skip_year_for_site(site, 2019)) and (start_date_2019 <= end_date_2019):
        df_af_2019 = df_af[(df_af.index >= start_date_2019) & (df_af.index <= end_date_2019)]
        df_mc_2019 = df_mc[(df_mc.index >= start_date_2019) & (df_mc.index <= end_date_2019)]
        
        if len(df_af_2019) > 0 and len(df_mc_2019) > 0:
            
            cumsum_nee_af = df_af_2019[var_cols_af].cumsum().mean(axis=1).dropna().iloc[-1] * factor
            std_nee_af = df_af_2019[var_cols_af].cumsum().std(axis=1).dropna().iloc[-1] * factor
            cumsum_nee_mc = df_mc_2019[var_cols_mc].cumsum().mean(axis=1).dropna().iloc[-1] * factor
            std_nee_mc = df_mc_2019[var_cols_mc].cumsum().std(axis=1).dropna().iloc[-1] * factor
            cumsum_et_af = df_af_2019[var_cols_et].cumsum().mean(axis=1).dropna().iloc[-1]
            std_et_af = df_af_2019[var_cols_et].cumsum().std(axis=1).dropna().iloc[-1]
            cumsum_et_mc = df_mc_2019[var_cols_et].cumsum().mean(axis=1).dropna().iloc[-1]
            std_et_mc = df_mc_2019[var_cols_et].cumsum().std(axis=1).dropna().iloc[-1]

    nee_et_annual_rows.append({
        'Site': site,
        'Management': 'AF',
        'Year': '2019',
        'Start_used': start_date_2019,
        'End_used': end_date_2019,
        'NEE_sum_gC_m-2': cumsum_nee_af,
        'NEE_sum_sd_gC_m-2': std_nee_af,
        'ET_sum_mm': cumsum_et_af,
        'ET_sum_sd_mm': std_et_af,
    })

    nee_et_annual_rows.append({
        'Site': site,
        'Management': 'MC',
        'Year': '2019',
        'Start_used': start_date_2019,
        'End_used': end_date_2019,
        'NEE_sum_gC_m-2': cumsum_nee_mc,
        'NEE_sum_sd_gC_m-2': std_nee_mc,
        'ET_sum_mm': cumsum_et_mc,
        'ET_sum_sd_mm': std_et_mc,
    })

    for year in range(2019, 2024):
        if skip_year_for_site(site, year + 1):
            continue

        start_date = pd.Timestamp(f"{year}-10-01")
        if year == 2021 and site == "Dornburg":
            start_date = pd.Timestamp(f"{year+1}-01-01")
        if year == 2020 and site == "Wendhausen":
            start_date = pd.Timestamp(f"{year+1}-04-01")
        end_date = pd.Timestamp(f"{year+1}-09-30 23:30")
        
        df_af_year = df_af[(df_af.index >= start_date) & (df_af.index <= end_date)]
        df_mc_year = df_mc[(df_mc.index >= start_date) & (df_mc.index <= end_date)]
        
        if len(df_af_year) == 0 or len(df_mc_year) == 0:
            continue
        
        cumsum_nee_af = df_af_year[var_cols_af].cumsum().mean(axis=1).dropna().iloc[-1] * factor
        std_nee_af = df_af_year[var_cols_af].cumsum().std(axis=1).dropna().iloc[-1] * factor
        cumsum_nee_mc = df_mc_year[var_cols_mc].cumsum().mean(axis=1).dropna().iloc[-1] * factor
        std_nee_mc = df_mc_year[var_cols_mc].cumsum().std(axis=1).dropna().iloc[-1] * factor
        cumsum_et_af = df_af_year[var_cols_et].cumsum().mean(axis=1).dropna().iloc[-1]
        std_et_af = df_af_year[var_cols_et].cumsum().std(axis=1).dropna().iloc[-1]
        cumsum_et_mc = df_mc_year[var_cols_et].cumsum().mean(axis=1).dropna().iloc[-1]
        std_et_mc = df_mc_year[var_cols_et].cumsum().std(axis=1).dropna().iloc[-1]
        
        nee_et_annual_rows.append({
            'Site': site,
            'Management': 'AF',
            'Year': f"{year+1}",
            'Start_used': start_date,
            'End_used': end_date,
            'NEE_sum_gC_m-2': cumsum_nee_af,
            'NEE_sum_sd_gC_m-2': std_nee_af,
            'ET_sum_mm': cumsum_et_af,
            'ET_sum_sd_mm': std_et_af,
        })
        nee_et_annual_rows.append({
            'Site': site,
            'Management': 'MC',
            'Year': f"{year+1}",
            'Start_used': start_date,
            'End_used': end_date,
            'NEE_sum_gC_m-2': cumsum_nee_mc,
            'NEE_sd_gC_m-2': std_nee_mc,
            'ET_sum_mm': cumsum_et_mc,
            'ET_sum_sd_mm': std_et_mc,
        })

df_nee_et_annual = pd.DataFrame(nee_et_annual_rows)
df_nee_et_annual.to_csv(os.path.join(dir_flux, "nee_et_annual_sums.csv"), index=False)

#%% Take values of C yield, NEE and NBP with uncertainties and export to latex table.
file_c_budget = r"C:\Users\Usuario\Desktop\PostDoc_Granada\Papers\Paper_WUE_agroforestry_4th_PhD_paper\biomass_carbon_content_2.csv"
df_c_budget = pd.read_csv(file_c_budget, sep=';', skiprows=2)

# First column = site, second column = station
site_col = df_c_budget.columns[0]
station_col = df_c_budget.columns[1]

cols_needed = [
    "Year",
    "C content increment (g C m-2)",
    "NEE (g C m-2)",
    "NBP = NEE + C_export (g C m-2)",
    "Uncertainty NEE (g C m-2)",
    "Uncertainty C yield (g C m-2)",
    "Combined uncertainty (g C m-2)"
]

df_c_budget = df_c_budget[
    df_c_budget[station_col].isin(["OC", "AF_mean"]) |
    ((df_c_budget[site_col].astype(str) == "Mariensee") & (df_c_budget[station_col].astype(str) == "OG"))
].copy()
df_c_budget = df_c_budget[[site_col, station_col] + cols_needed]

for c in cols_needed:
    df_c_budget[c] = pd.to_numeric(df_c_budget[c], errors='coerce')

# Exclude requested years/site-year combinations
exclude_mask = (
    (df_c_budget["Year"] == 2019) |
    ((df_c_budget[site_col].astype(str) == "Wendhausen") & (df_c_budget["Year"] == 2020)) |
    ((df_c_budget[site_col].astype(str) == "Dornburg") & (df_c_budget["Year"] == 2021))
)
df_c_budget = df_c_budget.loc[~exclude_mask].copy()

site_order = {s: i for i, s in enumerate(sites)}
station_order = {"AF_mean": 0, "OC": 1}
df_c_budget["_site_order"] = df_c_budget[site_col].map(site_order)
station_order = {"AF_mean": 0, "AF": 0, "OC": 1, "OG": 1}
df_c_budget["_station_order"] = df_c_budget[station_col].map(station_order).fillna(99)
df_c_budget = df_c_budget.sort_values(["_site_order", "Year", "_station_order", site_col, station_col])

# Average NBP per site-year-station and ratio AF / (OC or OG)
df_nbp_ratio = df_c_budget[[site_col, "Year", station_col, "NBP = NEE + C_export (g C m-2)"]].copy()
df_nbp_ratio["station_norm"] = df_nbp_ratio[station_col].replace({"AF_mean": "AF"})

nbp_avg = (
    df_nbp_ratio
    .groupby([site_col, "Year", "station_norm"], as_index=False)["NBP = NEE + C_export (g C m-2)"]
    .mean()
)

nbp_pivot = nbp_avg.pivot_table(
    index=[site_col, "Year"],
    columns="station_norm",
    values="NBP = NEE + C_export (g C m-2)",
    aggfunc="mean"
).reset_index()

nbp_pivot["NBP_OC_or_OG"] = nbp_pivot[[c for c in ["OC", "OG"] if c in nbp_pivot.columns]].mean(axis=1, skipna=True)
nbp_pivot["NBP_AF_to_OC_or_OG_ratio"] = nbp_pivot["AF"] / nbp_pivot["NBP_OC_or_OG"]

print("NBP ratio (AF / (OC or OG)) by site and year:")
for _, r in nbp_pivot.sort_values([site_col, "Year"]).iterrows():
    if pd.notna(r.get("AF", np.nan)) and pd.notna(r["NBP_OC_or_OG"]) and r["NBP_OC_or_OG"] != 0:
        print(f"{r[site_col]} {int(r['Year'])}: {r['NBP_AF_to_OC_or_OG_ratio']:.3f}")

# Average C export by site and station (AF, OC, OG)
df_export = df_c_budget[[site_col, "Year", station_col, "NBP = NEE + C_export (g C m-2)", "NEE (g C m-2)"]].copy()
df_export["station_norm"] = df_export[station_col].replace({"AF_mean": "AF"})
df_export["C_export (g C m-2)"] = (
    df_export["NBP = NEE + C_export (g C m-2)"] - df_export["NEE (g C m-2)"]
)

export_avg = (
    df_export[df_export["station_norm"].isin(["AF", "OC", "OG"])]
    .groupby([site_col, "station_norm"], as_index=False)["C_export (g C m-2)"]
    .mean()
)

print("Average C_export (g C m-2) by site (AF, OC, OG):")
for site in sorted(export_avg[site_col].unique()):
    vals = export_avg.loc[export_avg[site_col] == site].set_index("station_norm")["C_export (g C m-2)"]
    parts = []
    for st in ["AF", "OC", "OG"]:
        if st in vals.index and pd.notna(vals[st]):
            parts.append(f"{st}: {vals[st]:.1f}")
    if parts:
        print(f"{site}: " + ", ".join(parts))

station_display = df_c_budget[station_col].replace({"AF_mean": "AF"})

df_c_budget_latex = pd.DataFrame({
    "Site + station": df_c_budget[site_col].astype(str) + " " + station_display.astype(str),
    "Year": df_c_budget["Year"].map(lambda x: f"{int(x)}" if pd.notna(x) else ""),
    "C yield $\\pm$ uncertainty": df_c_budget.apply(
        lambda r: f"{r['C content increment (g C m-2)']:.1f} $\\pm$ {r['Uncertainty C yield (g C m-2)']:.1f}", axis=1
    ),
    "NEE $\\pm$ uncertainty": df_c_budget.apply(
        lambda r: f"{r['NEE (g C m-2)']:.1f} $\\pm$ {r['Uncertainty NEE (g C m-2)']:.1f}", axis=1
    ),
    "NBP": df_c_budget["NBP = NEE + C_export (g C m-2)"].map(lambda x: f"{x:.1f}"),
    "NBP $\\pm$ combined uncertainty": df_c_budget["Combined uncertainty (g C m-2)"].map(lambda x: f"$\\pm$ {x:.1f}" if pd.notna(x) else "")
})

latex_outfile = os.path.join(dir_flux, 'table_Cyield_NEE_NBP.tex')
with open(latex_outfile, 'w', encoding='utf-8') as f:
    f.write(df_c_budget_latex.to_latex(index=False, escape=False))

#%% Figure with carbon budgets.
# Create bar plots for annual NEE, C harvest (C export) and NBP for site-years
# import matplotlib as mpl
sites_bar = ['Dornburg', 'Forst', 'Mariensee', 'Wendhausen']
years = [2020, 2021, 2022, 2023, 2024]

# Aggregate NEE and NBP from df_c_budget by site and Year
df_c_budget_yearly = (
    df_c_budget.groupby([site_col, 'Station', 'Year'], as_index=False)
    .agg({
        'NEE (g C m-2)': 'sum',
        'NBP = NEE + C_export (g C m-2)': 'sum',
        'Combined uncertainty (g C m-2)': 'sum',
        'C content increment (g C m-2)': 'sum'
    })
)

# Plot
fig_cb, axs_cb = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
missing_site_years = {
    'Dornburg': {2021},
    'Forst': {2023},
    'Wendhausen': {2020},
    'Mariensee': {2022, 2023, 2024},
}
for i, site in enumerate(sites_bar):
    ax_cb = axs_cb[i]
    sub_af = df_c_budget_yearly[(df_c_budget_yearly[site_col] == site) & (df_c_budget_yearly['Station'] == 'AF_mean')].set_index('Year')
    sub_mc = df_c_budget_yearly[(df_c_budget_yearly[site_col] == site) & ((df_c_budget_yearly['Station'] == 'OC') | (df_c_budget_yearly['Station'] == 'OG'))].set_index('Year')
    # ensure all years present
    site_missing = missing_site_years.get(site, set())
    vals_nee_af = [float(sub_af.loc[y, 'NEE (g C m-2)']) if (y in sub_af.index and y not in site_missing) else np.nan for y in years]
    vals_cex_af = [float(sub_af.loc[y, 'C content increment (g C m-2)']) if (y in sub_af.index and y not in site_missing) else np.nan for y in years]
    vals_nbp_af = [float(sub_af.loc[y, 'NBP = NEE + C_export (g C m-2)']) if (y in sub_af.index and y not in site_missing) else np.nan for y in years]
    vals_nee_mc = [float(sub_mc.loc[y, 'NEE (g C m-2)']) if (y in sub_mc.index and y not in site_missing) else np.nan for y in years]
    vals_cex_mc = [float(sub_mc.loc[y, 'C content increment (g C m-2)']) if (y in sub_mc.index and y not in site_missing) else np.nan for y in years]
    vals_nbp_mc = [float(sub_mc.loc[y, 'NBP = NEE + C_export (g C m-2)']) if (y in sub_mc.index and y not in site_missing) else np.nan for y in years]
    vals_err_nbp_af = [float(sub_af.loc[y, 'Combined uncertainty (g C m-2)']) if (y in sub_af.index and y not in site_missing) else np.nan for y in years]
    vals_err_nbp_mc = [float(sub_mc.loc[y, 'Combined uncertainty (g C m-2)']) if (y in sub_mc.index and y not in site_missing) else np.nan for y in years]

    x = np.arange(len(years))
    width = 0.12
    offsets = {
        'AF': -0.18,
        'MC': 0.18,
    }

    # AF (grey/black)
    ax_cb.bar(x + offsets['AF'] - width, vals_nee_af, width=width, color='orange', alpha=0.4)
    ax_cb.bar(x + offsets['AF'], vals_cex_af, width=width, facecolor='white', edgecolor='orange', hatch='///')
    ax_cb.bar(x + offsets['AF'] + width, vals_nbp_af, yerr=vals_err_nbp_af, width=width, color='orange')

    # MC (blue palette)
    ax_cb.bar(x + offsets['MC'] - width, vals_nee_mc, width=width, color='darkblue', alpha=0.4)
    ax_cb.bar(x + offsets['MC'], vals_cex_mc, width=width, facecolor='none', edgecolor='darkblue', hatch='///')
    ax_cb.bar(x + offsets['MC'] + width, vals_nbp_mc, yerr=vals_err_nbp_mc, width=width, color='darkblue')

    ax_cb.axhline(0, color='black', linestyle='--', linewidth=1)

    ax_cb.set_ylabel(site,fontsize=15)
    # ax_cb.set_title(site)
    ax_cb.set_xticks(x)
    ax_cb.set_xticklabels([str(y) for y in years])
    ax_cb.tick_params(axis='both',labelsize=15)

legend_handles = [
    Line2D([0], [0], color='orange', alpha=0.4, marker='s', linestyle='None', markersize=8, label='NEE AF'),
    Line2D([0], [0], color='orange', marker='s', linestyle='None', markersize=8, label='C export AF'),
    Line2D([0], [0], color='orange', marker='s', linestyle='None', markersize=8, label='NBP AF'),
    Line2D([0], [0], color='darkblue', alpha=0.4, marker='s', linestyle='None', markersize=8, label='NEE OC/OG'),
    Line2D([0], [0], color='darkblue', marker='s', linestyle='None', markersize=8, label='C export OC/OG'),
    Line2D([0], [0], color='darkblue', marker='s', linestyle='None', markersize=8, label='NBP OC/OG'),
]

fig_cb.supylabel('C balance (g C m$^{-2}$ y$^{-1}$)',fontsize=15)
fig_cb.legend(handles=legend_handles, loc='center left', bbox_to_anchor=(0.8, 0.5), frameon=False, fontsize=14)

fig_cb.tight_layout(rect=[0, 0, 0.82, 1])
outpng = os.path.join(dir_fig, 'figure_annual_Cbudget_sites.png')
fig_cb.savefig(outpng, dpi=300) 

#%% Figure 3. WUE at weekly and monthly scales.
fig, ax = plt.subplots(4, 1, figsize=(12, 10))
cols_gpp_nt_af = ['GPP_NT_U2.5', 'GPP_NT_U50', 'GPP_NT_U97.5']
cols_gpp_dt_af = ['GPP_DT_U2.5', 'GPP_DT_U50', 'GPP_DT_U97.5']
cols_gpp_nt_mc = ['GPP_NT_U2.5', 'GPP_NT_U50', 'GPP_NT_U97.5']
cols_gpp_dt_mc = ['GPP_DT_U2.5', 'GPP_DT_U50', 'GPP_DT_U97.5']
cols_et = ['ET_U2.5', 'ET_U50', 'ET_U97.5']
factor = 1800 * 1e-6 * 12  # to convert from umol/m2/s to gC/m2 per half-hour
for i, site in enumerate(sites):
    df_af = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_AF.csv"))
    df_mc = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_MC.csv"))

    if site == "Wendhausen":
        cols_gpp_nt_mc = ['GPP_NT_U2.5', 'GPP_NT_U50', 'GPP_NT_U85']
        cols_gpp_dt_mc = ['GPP_DT_U2.5', 'GPP_DT_U50', 'GPP_DT_U85']

    # Align dataframes to start from the later of the two start dates
    start_date = max(df_af.index.min(), df_mc.index.min())
    df_af = df_af.loc[start_date:]
    df_mc = df_mc.loc[start_date:]

    # Calculate WUE on weekly and monthly scales
    # Weekly WUE
    df_af_weekly = df_af.resample('W').sum()
    df_mc_weekly = df_mc.resample('W').sum()
    wue_af_weekly = (((df_af_weekly[cols_gpp_nt_af].mean(axis=1) * 1800 * 1e-6 * 12) + 
                      (df_af_weekly[cols_gpp_dt_af].mean(axis=1) * 1800 * 1e-6 * 12)) / 2) / df_af_weekly[cols_et].mean(axis=1)
    wue_mc_weekly = (((df_mc_weekly[cols_gpp_nt_mc].mean(axis=1) * 1800 * 1e-6 * 12) + 
                      (df_mc_weekly[cols_gpp_dt_mc].mean(axis=1) * 1800 * 1e-6 * 12)) / 2) / df_mc_weekly[cols_et].mean(axis=1)

    delta_et_af = df_af_weekly[cols_et].std(axis=1)
    delta_et_mc = df_mc_weekly[cols_et].std(axis=1)

    delta_wue_dt_af = np.sqrt(delta_et_af**2/9 + df_af_weekly[cols_gpp_dt_af].sum(axis=1) * 1800*1e-6*12 **2 / 9 * (1/df_af_weekly[cols_et].mean(axis=1)**4) * df_af_weekly[cols_gpp_dt_af].std(axis=1)*1800*1e-6*12**2)
    delta_wue_nt_af = np.sqrt(delta_et_af**2/9 + df_af_weekly[cols_gpp_nt_af].sum(axis=1) * 1800*1e-6*12 **2 / 9 * (1/df_af_weekly[cols_et].mean(axis=1)**4) * df_af_weekly[cols_gpp_nt_af].std(axis=1)*1800*1e-6*12**2)
    delta_wue_af = np.sqrt(delta_wue_dt_af**2 + delta_wue_nt_af**2)/2

    delta_wue_dt_mc = np.sqrt(delta_et_mc**2/9 + df_mc_weekly[cols_gpp_dt_mc].sum(axis=1) * 1800*1e-6*12 **2 / 9 * (1/df_mc_weekly[cols_et].mean(axis=1)**4) * df_mc_weekly[cols_gpp_dt_mc].std(axis=1)*1800*1e-6*12**2)
    delta_wue_nt_mc = np.sqrt(delta_et_mc**2/9 + df_mc_weekly[cols_gpp_nt_mc].sum(axis=1) * 1800*1e-6*12 **2 / 9 * (1/df_mc_weekly[cols_et].mean(axis=1)**4) * df_mc_weekly[cols_gpp_nt_mc].std(axis=1)*1800*1e-6*12**2)
    delta_wue_mc = np.sqrt(delta_wue_dt_mc**2 + delta_wue_nt_mc**2)/2

    # Plot weekly WUE
    ax[i].plot(wue_af_weekly.index, wue_af_weekly.values, label='AF weekly', color='blue', alpha=0.7)
    ax[i].plot(wue_mc_weekly.index, wue_mc_weekly.values, label='OC/OG weekly', color='orange', alpha=0.7)
    # Plot weekly WUE with uncertainty bands
    #wue_af_weekly_std = df_af_weekly[cols_gpp_dt_af+cols_gpp_nt_af] * 1800 * 1e-6 * 12 / df_af_weekly[cols_et].mean(axis=1) / 6
    #wue_mc_weekly_std = df_mc_weekly[cols_gpp_dt_mc+cols_gpp_nt_mc] * 1800 * 1e-6 * 12 / df_mc_weekly[cols_et].mean(axis=1) / 6

    # new error
    df_af_weekly["WUE_NT_U2.5"] = df_af_weekly['GPP_NT_U2.5'] * factor / df_af_weekly['ET_U2.5']
    df_af_weekly["WUE_NT_U50"] = df_af_weekly['GPP_NT_U50'] * factor / df_af_weekly['ET_U50']
    df_af_weekly["WUE_NT_U97.5"] = df_af_weekly['GPP_NT_U97.5'] * factor / df_af_weekly['ET_U97.5']
    df_af_weekly["WUE_DT_U2.5"] = df_af_weekly['GPP_DT_U2.5'] * factor / df_af_weekly['ET_U2.5']
    df_af_weekly["WUE_DT_U50"] = df_af_weekly['GPP_DT_U50'] * factor / df_af_weekly['ET_U50']
    df_af_weekly["WUE_DT_U97.5"] = df_af_weekly['GPP_DT_U97.5'] * factor / df_af_weekly['ET_U97.5']
    df_mc_weekly["WUE_NT_U2.5"] = df_mc_weekly[cols_gpp_nt_mc[0]] * factor / df_mc_weekly['ET_U2.5']
    df_mc_weekly["WUE_NT_U50"] = df_mc_weekly[cols_gpp_nt_mc[1]] * factor / df_mc_weekly['ET_U50']
    df_mc_weekly["WUE_NT_U97.5"] = df_mc_weekly[cols_gpp_nt_mc[2]] * factor / df_mc_weekly['ET_U97.5']
    df_mc_weekly["WUE_DT_U2.5"] = df_mc_weekly[cols_gpp_dt_mc[0]] * factor / df_mc_weekly['ET_U2.5']
    df_mc_weekly["WUE_DT_U50"] = df_mc_weekly[cols_gpp_dt_mc[1]] * factor / df_mc_weekly['ET_U50']
    df_mc_weekly["WUE_DT_U97.5"] = df_mc_weekly[cols_gpp_dt_mc[2]] * factor / df_mc_weekly['ET_U97.5']
    wue_af_weekly_std = df_af_weekly[["WUE_NT_U2.5", "WUE_NT_U50", "WUE_NT_U97.5", "WUE_DT_U2.5", "WUE_DT_U50", "WUE_DT_U97.5"]].std(axis=1)
    wue_mc_weekly_std = df_mc_weekly[["WUE_NT_U2.5", "WUE_NT_U50", "WUE_NT_U97.5", "WUE_DT_U2.5", "WUE_DT_U50", "WUE_DT_U97.5"]].std(axis=1)
    delta_wue_af = wue_af_weekly_std
    delta_wue_mc = wue_mc_weekly_std

    ax[i].fill_between(wue_af_weekly.index,
                        wue_af_weekly - delta_wue_af,
                        wue_af_weekly + delta_wue_af,
                        color='blue', alpha=0.2)
    ax[i].fill_between(wue_mc_weekly.index,
                        wue_mc_weekly - delta_wue_mc,
                        wue_mc_weekly + delta_wue_mc,
                        color='orange', alpha=0.2)

    # Monthly WUE
    df_af_monthly = df_af.resample('M').sum()
    df_mc_monthly = df_mc.resample('M').sum()
    wue_af_monthly = (((df_af_monthly[cols_gpp_nt_af].mean(axis=1) * 1800 * 1e-6 * 12) + 
                      (df_af_monthly[cols_gpp_dt_af].mean(axis=1) * 1800 * 1e-6 * 12)) / 2) / df_af_monthly[cols_et].mean(axis=1)
    wue_mc_monthly = (((df_mc_monthly[cols_gpp_nt_mc].mean(axis=1) * 1800 * 1e-6 * 12) + 
                      (df_mc_monthly[cols_gpp_dt_mc].mean(axis=1) * 1800 * 1e-6 * 12)) / 2) / df_mc_monthly[cols_et].mean(axis=1)

    delta_et_af_monthly = df_af_monthly[cols_et].std(axis=1)
    delta_et_mc_monthly = df_mc_monthly[cols_et].std(axis=1)
    delta_wue_dt_af_monthly = np.sqrt(delta_et_af_monthly**2/9 + df_af_monthly[cols_gpp_dt_af].sum(axis=1) * 1800*1e-6*12 **2 / 9 * (1/df_af_monthly[cols_et].mean(axis=1)**4) * df_af_monthly[cols_gpp_dt_af].std(axis=1)*1800*1e-6*12**2)
    delta_wue_nt_af_monthly = np.sqrt(delta_et_af_monthly**2/9 + df_af_monthly[cols_gpp_nt_af].sum(axis=1) * 1800*1e-6*12 **2 / 9 * (1/df_af_monthly[cols_et].mean(axis=1)**4) * df_af_monthly[cols_gpp_nt_af].std(axis=1)*1800*1e-6*12**2)
    delta_wue_af_monthly = np.sqrt(delta_wue_dt_af_monthly**2 + delta_wue_nt_af_monthly**2)/2
    delta_wue_dt_mc_monthly = np.sqrt(delta_et_mc_monthly**2/9 + df_mc_monthly[cols_gpp_dt_mc].sum(axis=1) * 1800*1e-6*12 **2 / 9 * (1/df_mc_monthly[cols_et].mean(axis=1)**4) * df_mc_monthly[cols_gpp_dt_mc].std(axis=1)*1800*1e-6*12**2)
    delta_wue_nt_mc_monthly = np.sqrt(delta_et_mc_monthly**2/9 + df_mc_monthly[cols_gpp_nt_mc].sum(axis=1) * 1800*1e-6*12 **2 / 9 * (1/df_mc_monthly[cols_et].mean(axis=1)**4) * df_mc_monthly[cols_gpp_nt_mc].std(axis=1)*1800*1e-6*12**2)
    delta_wue_mc_monthly = np.sqrt(delta_wue_dt_mc_monthly**2 + delta_wue_nt_mc_monthly**2)/2
    
    # new error
    df_af_monthly["WUE_NT_U2.5"] = df_af_monthly['GPP_NT_U2.5'] * factor / df_af_monthly['ET_U2.5']
    df_af_monthly["WUE_NT_U50"] = df_af_monthly['GPP_NT_U50'] * factor / df_af_monthly['ET_U50']
    df_af_monthly["WUE_NT_U97.5"] = df_af_monthly['GPP_NT_U97.5'] * factor / df_af_monthly['ET_U97.5']
    df_af_monthly["WUE_DT_U2.5"] = df_af_monthly['GPP_DT_U2.5'] * factor / df_af_monthly['ET_U2.5']
    df_af_monthly["WUE_DT_U50"] = df_af_monthly['GPP_DT_U50'] * factor / df_af_monthly['ET_U50']
    df_af_monthly["WUE_DT_U97.5"] = df_af_monthly['GPP_DT_U97.5'] * factor / df_af_monthly['ET_U97.5']
    df_mc_monthly["WUE_NT_U2.5"] = df_mc_monthly[cols_gpp_nt_mc[0]] * factor / df_mc_monthly['ET_U2.5']
    df_mc_monthly["WUE_NT_U50"] = df_mc_monthly[cols_gpp_nt_mc[1]] * factor / df_mc_monthly['ET_U50']
    df_mc_monthly["WUE_NT_U97.5"] = df_mc_monthly[cols_gpp_nt_mc[2]] * factor / df_mc_monthly['ET_U97.5']
    df_mc_monthly["WUE_DT_U2.5"] = df_mc_monthly[cols_gpp_dt_mc[0]] * factor / df_mc_monthly['ET_U2.5']
    df_mc_monthly["WUE_DT_U50"] = df_mc_monthly[cols_gpp_dt_mc[1]] * factor / df_mc_monthly['ET_U50']
    df_mc_monthly["WUE_DT_U97.5"] = df_mc_monthly[cols_gpp_dt_mc[2]] * factor / df_mc_monthly['ET_U97.5']
    wue_af_monthly_std = df_af_monthly[["WUE_NT_U2.5", "WUE_NT_U50", "WUE_NT_U97.5", "WUE_DT_U2.5", "WUE_DT_U50", "WUE_DT_U97.5"]].std(axis=1)
    wue_mc_monthly_std = df_mc_monthly[["WUE_NT_U2.5", "WUE_NT_U50", "WUE_NT_U97.5", "WUE_DT_U2.5", "WUE_DT_U50", "WUE_DT_U97.5"]].std(axis=1)
    delta_wue_af_monthly = wue_af_monthly_std
    delta_wue_mc_monthly = wue_mc_monthly_std

    # Plot monthly WUE
    ax[i].plot(wue_af_monthly.index, wue_af_monthly.values, label='AF monthly', color='blue', linestyle='--', alpha=0.9)
    ax[i].plot(wue_mc_monthly.index, wue_mc_monthly.values, label='OC/OG monthly', color='orange', linestyle='--', alpha=0.9)
    # Plot monthly WUE with uncertainty bands
    ax[i].fill_between(wue_af_monthly.index,    
                        wue_af_monthly - delta_wue_af_monthly,
                        wue_af_monthly + delta_wue_af_monthly,
                        color='blue', alpha=0.1)
    ax[i].fill_between(wue_mc_monthly.index,
                        wue_mc_monthly - delta_wue_mc_monthly,
                        wue_mc_monthly + delta_wue_mc_monthly,
                        color='orange', alpha=0.1)

    ax[i].set_ylabel(f'{site}', fontsize=15)
    ax[i].set_ylim(0, 30)
    ax[i].tick_params(axis='both', labelsize=15)
    ax[i].set_xlim(pd.Timestamp("2019-05-01"), pd.Timestamp("2024-10-31"))
    if i < len(sites) - 1:
        ax[i].set_xticklabels([])
handles, labels = ax[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='center left', bbox_to_anchor=(0.98, 0.5), fontsize=15, frameon=True)
fig.subplots_adjust(right=0.95)
fig.tight_layout()
fig.savefig(os.path.join(dir_fig, 'f03.png'), bbox_inches='tight')
plt.close(fig)

#%% Figure 3a: plot WUE weekly and monthly but only growing season values.
fig, ax = plt.subplots(4, 1, figsize=(17, 10))
cols_gpp_nt_af = ['GPP_NT_U2.5', 'GPP_NT_U50', 'GPP_NT_U97.5']
cols_gpp_dt_af = ['GPP_DT_U2.5', 'GPP_DT_U50', 'GPP_DT_U97.5']
cols_gpp_nt_mc = ['GPP_NT_U2.5', 'GPP_NT_U50', 'GPP_NT_U97.5']
cols_gpp_dt_mc = ['GPP_DT_U2.5', 'GPP_DT_U50', 'GPP_DT_U97.5']
cols_et = ['ET_U2.5', 'ET_U50', 'ET_U97.5']
factor = 1800 * 1e-6 * 12  # to convert from umol/m2/s to gC/m2 per half-hour
for i, site in enumerate(sites):
    df_af = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_AF.csv"))
    df_mc = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_MC.csv"))

    if site == "Wendhausen":
        cols_gpp_nt_mc = ['GPP_NT_U2.5', 'GPP_NT_U50', 'GPP_NT_U85']
        cols_gpp_dt_mc = ['GPP_DT_U2.5', 'GPP_DT_U50', 'GPP_DT_U85']

    # Align dataframes to start from the later of the two start dates
    start_date = max(df_af.index.min(), df_mc.index.min())
    df_af = df_af.loc[start_date:]
    df_mc = df_mc.loc[start_date:]

    # Filter data to only include March 15 - October 15 each year
    years = range(df_af.index.min().year, df_af.index.max().year + 1)
    mask_af = pd.Series(False, index=df_af.index)
    mask_mc = pd.Series(False, index=df_mc.index)
    for year in years:
        start = pd.Timestamp(f"{year}-02-15")
        end = pd.Timestamp(f"{year}-11-01 23:30")
        mask_af |= (df_af.index >= start) & (df_af.index <= end)
        mask_mc |= (df_mc.index >= start) & (df_mc.index <= end)
    
    df_af = df_af[mask_af]
    df_mc = df_mc[mask_mc]

    # Calculate WUE on weekly and monthly scales
    # Weekly WUE
    df_af_weekly = df_af.resample('W').sum()
    df_mc_weekly = df_mc.resample('W').sum()
    wue_af_weekly = (((df_af_weekly[cols_gpp_nt_af].mean(axis=1) * 1800 * 1e-6 * 12) + 
                      (df_af_weekly[cols_gpp_dt_af].mean(axis=1) * 1800 * 1e-6 * 12)) / 2) / df_af_weekly[cols_et].mean(axis=1)
    wue_mc_weekly = (((df_mc_weekly[cols_gpp_nt_mc].mean(axis=1) * 1800 * 1e-6 * 12) + 
                      (df_mc_weekly[cols_gpp_dt_mc].mean(axis=1) * 1800 * 1e-6 * 12)) / 2) / df_mc_weekly[cols_et].mean(axis=1)

    delta_et_af = df_af_weekly[cols_et].std(axis=1)
    delta_et_mc = df_mc_weekly[cols_et].std(axis=1)

    # Plot weekly WUE
    wue_af_weekly = wue_af_weekly.mask(wue_af_weekly > 10)
    wue_mc_weekly = wue_mc_weekly.mask(wue_mc_weekly > 10)
    ax[i].plot(wue_af_weekly.index, wue_af_weekly.values, label='AF weekly', color='blue', alpha=0.7)
    ax[i].plot(wue_mc_weekly.index, wue_mc_weekly.values, label='OC/OG weekly', color='orange', alpha=0.7)

    # new error
    df_af_weekly["WUE_NT_U2.5"] = df_af_weekly['GPP_NT_U2.5'] * factor / df_af_weekly['ET_U2.5']
    df_af_weekly["WUE_NT_U50"] = df_af_weekly['GPP_NT_U50'] * factor / df_af_weekly['ET_U50']
    df_af_weekly["WUE_NT_U97.5"] = df_af_weekly['GPP_NT_U97.5'] * factor / df_af_weekly['ET_U97.5']
    df_af_weekly["WUE_DT_U2.5"] = df_af_weekly['GPP_DT_U2.5'] * factor / df_af_weekly['ET_U2.5']
    df_af_weekly["WUE_DT_U50"] = df_af_weekly['GPP_DT_U50'] * factor / df_af_weekly['ET_U50']
    df_af_weekly["WUE_DT_U97.5"] = df_af_weekly['GPP_DT_U97.5'] * factor / df_af_weekly['ET_U97.5']
    df_mc_weekly["WUE_NT_U2.5"] = df_mc_weekly[cols_gpp_nt_mc[0]] * factor / df_mc_weekly['ET_U2.5']
    df_mc_weekly["WUE_NT_U50"] = df_mc_weekly[cols_gpp_nt_mc[1]] * factor / df_mc_weekly['ET_U50']
    df_mc_weekly["WUE_NT_U97.5"] = df_mc_weekly[cols_gpp_nt_mc[2]] * factor / df_mc_weekly['ET_U97.5']
    df_mc_weekly["WUE_DT_U2.5"] = df_mc_weekly[cols_gpp_dt_mc[0]] * factor / df_mc_weekly['ET_U2.5']
    df_mc_weekly["WUE_DT_U50"] = df_mc_weekly[cols_gpp_dt_mc[1]] * factor / df_mc_weekly['ET_U50']
    df_mc_weekly["WUE_DT_U97.5"] = df_mc_weekly[cols_gpp_dt_mc[2]] * factor / df_mc_weekly['ET_U97.5']
    wue_af_weekly_std = df_af_weekly[["WUE_NT_U2.5", "WUE_NT_U50", "WUE_NT_U97.5", "WUE_DT_U2.5", "WUE_DT_U50", "WUE_DT_U97.5"]].std(axis=1)
    wue_mc_weekly_std = df_mc_weekly[["WUE_NT_U2.5", "WUE_NT_U50", "WUE_NT_U97.5", "WUE_DT_U2.5", "WUE_DT_U50", "WUE_DT_U97.5"]].std(axis=1)
    delta_wue_af = wue_af_weekly_std
    delta_wue_mc = wue_mc_weekly_std

    ax[i].fill_between(wue_af_weekly.index,
                        wue_af_weekly - delta_wue_af,
                        wue_af_weekly + delta_wue_af,
                        color='blue', alpha=0.2)
    ax[i].fill_between(wue_mc_weekly.index,
                        wue_mc_weekly - delta_wue_mc,
                        wue_mc_weekly + delta_wue_mc,
                        color='orange', alpha=0.2)

    # Monthly WUE
    df_af_monthly = df_af.resample('M').sum()
    df_mc_monthly = df_mc.resample('M').sum()
    wue_af_monthly = (((df_af_monthly[cols_gpp_nt_af].mean(axis=1) * 1800 * 1e-6 * 12) + 
                      (df_af_monthly[cols_gpp_dt_af].mean(axis=1) * 1800 * 1e-6 * 12)) / 2) / df_af_monthly[cols_et].mean(axis=1)
    wue_mc_monthly = (((df_mc_monthly[cols_gpp_nt_mc].mean(axis=1) * 1800 * 1e-6 * 12) + 
                      (df_mc_monthly[cols_gpp_dt_mc].mean(axis=1) * 1800 * 1e-6 * 12)) / 2) / df_mc_monthly[cols_et].mean(axis=1)

    # new error
    df_af_monthly["WUE_NT_U2.5"] = df_af_monthly['GPP_NT_U2.5'] * factor / df_af_monthly['ET_U2.5']
    df_af_monthly["WUE_NT_U50"] = df_af_monthly['GPP_NT_U50'] * factor / df_af_monthly['ET_U50']
    df_af_monthly["WUE_NT_U97.5"] = df_af_monthly['GPP_NT_U97.5'] * factor / df_af_monthly['ET_U97.5']
    df_af_monthly["WUE_DT_U2.5"] = df_af_monthly['GPP_DT_U2.5'] * factor / df_af_monthly['ET_U2.5']
    df_af_monthly["WUE_DT_U50"] = df_af_monthly['GPP_DT_U50'] * factor / df_af_monthly['ET_U50']
    df_af_monthly["WUE_DT_U97.5"] = df_af_monthly['GPP_DT_U97.5'] * factor / df_af_monthly['ET_U97.5']
    df_mc_monthly["WUE_NT_U2.5"] = df_mc_monthly[cols_gpp_nt_mc[0]] * factor / df_mc_monthly['ET_U2.5']
    df_mc_monthly["WUE_NT_U50"] = df_mc_monthly[cols_gpp_nt_mc[1]] * factor / df_mc_monthly['ET_U50']
    df_mc_monthly["WUE_NT_U97.5"] = df_mc_monthly[cols_gpp_nt_mc[2]] * factor / df_mc_monthly['ET_U97.5']
    df_mc_monthly["WUE_DT_U2.5"] = df_mc_monthly[cols_gpp_dt_mc[0]] * factor / df_mc_monthly['ET_U2.5']
    df_mc_monthly["WUE_DT_U50"] = df_mc_monthly[cols_gpp_dt_mc[1]] * factor / df_mc_monthly['ET_U50']
    df_mc_monthly["WUE_DT_U97.5"] = df_mc_monthly[cols_gpp_dt_mc[2]] * factor / df_mc_monthly['ET_U97.5']
    wue_af_monthly_std = df_af_monthly[["WUE_NT_U2.5", "WUE_NT_U50", "WUE_NT_U97.5", "WUE_DT_U2.5", "WUE_DT_U50", "WUE_DT_U97.5"]].std(axis=1)
    wue_mc_monthly_std = df_mc_monthly[["WUE_NT_U2.5", "WUE_NT_U50", "WUE_NT_U97.5", "WUE_DT_U2.5", "WUE_DT_U50", "WUE_DT_U97.5"]].std(axis=1)
    delta_wue_af_monthly = wue_af_monthly_std
    delta_wue_mc_monthly = wue_mc_monthly_std

    # Plot monthly WUE
    wue_af_monthly = wue_af_monthly.mask(wue_af_monthly > 10)
    wue_mc_monthly = wue_mc_monthly.mask(wue_mc_monthly > 10)
    ax[i].plot(wue_af_monthly.index, wue_af_monthly.values, label='AF monthly', color='blue', linestyle='--', alpha=0.9)
    ax[i].plot(wue_mc_monthly.index, wue_mc_monthly.values, label='OC/OG monthly', color='orange', linestyle='--', alpha=0.9)
    # Plot monthly WUE with uncertainty bands
    ax[i].fill_between(wue_af_monthly.index,    
                        wue_af_monthly - delta_wue_af_monthly,
                        wue_af_monthly + delta_wue_af_monthly,
                        color='blue', alpha=0.1)
    ax[i].fill_between(wue_mc_monthly.index,
                        wue_mc_monthly - delta_wue_mc_monthly,
                        wue_mc_monthly + delta_wue_mc_monthly,
                        color='orange', alpha=0.1)

    ax[i].set_ylabel(f'\n{site}', fontsize=15)
    ax[i].set_ylim(0, 11)
    ax[i].tick_params(axis='both', labelsize=15)
    ax[i].set_xlim(pd.Timestamp("2019-05-01"), pd.Timestamp("2024-11-01"))
    if i < len(sites) - 1:
        ax[i].set_xticklabels([])

    # Add shaded areas for crops
    if site != "Mariensee":
        for crop_idx, (crop_start, crop_end) in enumerate(zip(dict_crops[site]['start'], dict_crops[site]['end'])):
            if crop_start.year == 2019:
                crop_start = max(crop_start, pd.Timestamp("2019-05-01"))
            ax[i].axvspan(crop_start, crop_end, color='grey', alpha=0.3)
            
            mid_date = crop_start + (crop_end - crop_start) / 2
            crop_name = dict_crops[site]['crop'][crop_idx]
            if crop_start.year == 2019:
                if site == 'Dornburg':
                    crop_name = 'summer\nbarley'
                    mid_date = pd.to_datetime('2019-07-15 00:00')
                if site == 'Forst':
                    crop_name = 'summer\nbarley'
                    mid_date = pd.to_datetime('2019-07-15 00:00')
                ax[i].text(mid_date, 11 * 0.8, crop_name, 
                      rotation=0, ha='center', va='top', fontsize=15, style='italic')
            else:
                ax[i].text(mid_date, 11 * 0.9, crop_name, 
                      rotation=0, ha='center', va='top', fontsize=15, style='italic')
    else:
        harvest_dates = [pd.Timestamp("2019-06-23"), pd.Timestamp("2020-06-19"), pd.Timestamp("2021-08-16")]
        for date in harvest_dates:
            ax[i].axvline(x=date, color='grey', linestyle='--', linewidth=2)
    
    ax[i].text(pd.Timestamp("2019-05-10"), 11*0.9, letters[i], fontsize=15)

fig.supylabel('WUE (g C m$^{-2}$ kg$^{-1}$ H$_{2}$O)',fontsize=15)
handles, labels = ax[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='center left', bbox_to_anchor=(0.99, 0.5), fontsize=15, frameon=True)
fig.subplots_adjust(right=0.95)
fig.tight_layout()
fig.savefig(os.path.join(dir_fig, 'f04_growing_season.png'), bbox_inches='tight')
plt.close(fig)

#%% Table 1?. WUE at annual and multiannual scales, considering only crop growing season or full year.
# Calculate WUE for growing season (Feb 15 - Nov 1) at annual and multiannual scales
wue_data = {}
factor = 1800 * 1e-6 * 12  # to convert from umol/m2/s to gC/m2 per half-hour
for site in sites:
    df_af = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_AF.csv"))
    df_mc = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_MC.csv"))
    
    if site == "Wendhausen":
        cols_gpp_nt_mc = ['GPP_NT_U2.5', 'GPP_NT_U50', 'GPP_NT_U85']
        cols_gpp_dt_mc = ['GPP_DT_U2.5', 'GPP_DT_U50', 'GPP_DT_U85']
    else:
        cols_gpp_nt_mc = ['GPP_NT_U2.5', 'GPP_NT_U50', 'GPP_NT_U97.5']
        cols_gpp_dt_mc = ['GPP_DT_U2.5', 'GPP_DT_U50', 'GPP_DT_U97.5']
    
    cols_gpp_nt_af = ['GPP_NT_U2.5', 'GPP_NT_U50', 'GPP_NT_U97.5']
    cols_gpp_dt_af = ['GPP_DT_U2.5', 'GPP_DT_U50', 'GPP_DT_U97.5']
    cols_et_af = ['ET_U2.5', 'ET_U50', 'ET_U97.5']
    cols_et_mc = ['ET_U2.5', 'ET_U50', 'ET_U97.5']
    
    start_date = max(df_af.index.min(), df_mc.index.min())
    df_af = df_af.loc[start_date:]
    df_mc = df_mc.loc[start_date:]
    
    wue_site = {'Site': site}
    
    for year in range(2019, 2025):
        start = pd.Timestamp(f"{year}-02-15")
        end = pd.Timestamp(f"{year}-11-01 23:30")
        
        df_af_period = df_af[(df_af.index >= start) & (df_af.index <= end)]
        df_mc_period = df_mc[(df_mc.index >= start) & (df_mc.index <= end)]
        
        if len(df_af_period) == 0 or len(df_mc_period) == 0:
            wue_site[year] = np.nan
            continue
        
        wue_values_af = []
        wue_values_mc = []
        gpp_values_af = []
        et_values_af = []
        gpp_values_mc = []
        et_values_mc = []
        for jj,col in enumerate(cols_gpp_nt_af):
            gpp_values_af.append(df_af_period[col].sum() * factor)
            et_values_af.append(df_af_period[cols_et_af[jj]].sum())
            wue_values_af.append(df_af_period[col].sum() * factor/df_af_period[cols_et_af[jj]].sum())
            
            gpp_values_mc.append(df_mc_period[cols_gpp_nt_mc[jj]].sum() * factor)
            et_values_mc.append(df_mc_period[cols_et_mc[jj]].sum())
            wue_values_mc.append(df_mc_period[cols_gpp_nt_mc[jj]].sum() * factor/df_mc_period[cols_et_mc[jj]].sum())
        for jj,col in enumerate(cols_gpp_dt_af):
            gpp_values_af.append(df_af_period[col].sum() * factor)
            et_values_af.append(df_af_period[cols_et_af[jj]].sum())
            wue_values_af.append(df_af_period[col].sum() * factor/df_af_period[cols_et_af[jj]].sum())
            
            gpp_values_mc.append(df_mc_period[cols_gpp_dt_mc[jj]].sum() * factor)
            et_values_mc.append(df_mc_period[cols_et_mc[jj]].sum())
            wue_values_mc.append(df_mc_period[cols_gpp_dt_mc[jj]].sum() * factor/df_mc_period[cols_et_mc[jj]].sum())
        
        wue_site[f'{year}_AF'] = np.nanmean(wue_values_af)
        wue_site[f'{year}_AF_std'] = np.nanstd(wue_values_af)
        wue_site[f'{year}_MC'] = np.nanmean(wue_values_mc)
        wue_site[f'{year}_MC_std'] = np.nanstd(wue_values_mc)

    # Calculate multiannual WUE
    
    start = pd.Timestamp("2019-02-15")
    end = pd.Timestamp("2024-11-01 23:30")
    
    df_af_period = df_af[(df_af.index >= start) & (df_af.index <= end)]
    df_mc_period = df_mc[(df_mc.index >= start) & (df_mc.index <= end)]
    
    wue_values_af = []
    wue_values_mc = []
    gpp_values_af = []
    et_values_af = []
    gpp_values_mc = []
    et_values_mc = []
    for jj,col in enumerate(cols_gpp_nt_af):
        gpp_values_af.append(df_af_period[col].sum() * factor)
        et_values_af.append(df_af_period[cols_et_af[jj]].sum())
        wue_values_af.append(df_af_period[col].sum() * factor/df_af_period[cols_et_af[jj]].sum())
        
        gpp_values_mc.append(df_mc_period[cols_gpp_nt_mc[jj]].sum() * factor)
        et_values_mc.append(df_mc_period[cols_et_mc[jj]].sum())
        wue_values_mc.append(df_mc_period[cols_gpp_nt_mc[jj]].sum() * factor/df_mc_period[cols_et_mc[jj]].sum())
    for jj,col in enumerate(cols_gpp_dt_af):
        gpp_values_af.append(df_af_period[col].sum() * factor)
        et_values_af.append(df_af_period[cols_et_af[jj]].sum())
        wue_values_af.append(df_af_period[col].sum() * factor/df_af_period[cols_et_af[jj]].sum())
        
        gpp_values_mc.append(df_mc_period[cols_gpp_dt_mc[jj]].sum() * factor)
        et_values_mc.append(df_mc_period[cols_et_mc[jj]].sum())
        wue_values_mc.append(df_mc_period[cols_gpp_dt_mc[jj]].sum() * factor/df_mc_period[cols_et_mc[jj]].sum())
    
    wue_site['Multiannual_AF'] = np.nanmean(wue_values_af)
    wue_site['Multiannual_std_AF'] = np.nanstd(wue_values_af)
    wue_site['Multiannual_MC'] = np.nanmean(wue_values_mc)
    wue_site['Multiannual_std_MC'] = np.nanstd(wue_values_mc)
    
    wue_data[site] = wue_site 

# Create DataFrame from wue_data dictionary and reshape to show AF and MC on separate rows
df_wue_list = []
for site in sites:
    site_data = wue_data[site]
    # Create AF row
    af_row = {'Site': f'{site} AF'}
    mc_row = {'Site': f'{site} MC'}
    
    if site=='Mariensee':
        del site_data[2022]
        del site_data[2023]
        del site_data[2024]
    
    for key, value in site_data.items():
        if key != 'Site':
            if '_AF' in key:
                af_row[key.replace('_AF', '')] = value
            elif '_MC' in key:
                mc_row[key.replace('_MC', '')] = value
            elif key not in af_row and key not in mc_row:
                af_row[key] = value
                mc_row[key] = value
    
    # Add crop columns for each year
    if site != "Mariensee":
        for year_idx, year in enumerate(dict_crops[site]['years']):
            crop_name = dict_crops[site]['crop'][year_idx]
            af_row[f'{year}_crop'] = crop_name
            mc_row[f'{year}_crop'] = crop_name
    
    df_wue_list.append(af_row)
    df_wue_list.append(mc_row)

df_wue = pd.DataFrame(df_wue_list)
df_wue = df_wue.set_index('Site')

# Save to CSV
df_wue.to_csv(os.path.join(dir_fig, 'WUE_annual_multiannual.csv'))

#%% Calculate average WUE for summer crops - AF only
# Summer crops: summer barley, bristle oat, maize
summer_crops = ['summer barley', 'bristle oat', 'maize']
summer_wue_af = []

for site in ['Dornburg', 'Forst', 'Wendhausen']:
    site_data = wue_data[site]
    for year_idx, year in enumerate(dict_crops[site]['years']):
        crop_name = dict_crops[site]['crop'][year_idx]
        if crop_name in summer_crops:
            key_af = f"{year}_AF"
            if key_af in site_data:
                summer_wue_af.append(site_data[key_af])

avg_summer_wue_af = np.nanmean(summer_wue_af) if summer_wue_af else None
print(f"Average WUE for summer crops - AF: {avg_summer_wue_af:.2f}" if avg_summer_wue_af else "No summer crop data found")

#%% Calculate average WUE for winter crops - AF only
# Winter crops: winter wheat, winter barley, winter rapeseed
winter_crops = ['winter wheat', 'winter barley', 'winter rapeseed']
winter_wue_af = []

for site in ['Dornburg', 'Forst', 'Wendhausen']:
    site_data = wue_data[site]
    for year_idx, year in enumerate(dict_crops[site]['years']):
        crop_name = dict_crops[site]['crop'][year_idx]
        if crop_name in winter_crops:
            key_af = f"{year}_AF"
            if key_af in site_data:
                winter_wue_af.append(site_data[key_af])

avg_winter_wue_af = np.nanmean(winter_wue_af) if winter_wue_af else None
print(f"Average WUE for winter crops - AF: {avg_winter_wue_af:.2f}" if avg_winter_wue_af else "No winter crop data found")

#%% Calculate average WUE for summer crops - MC only
# Summer crops: summer barley, bristle oat, maize
summer_wue_mc = []

for site in ['Dornburg', 'Forst', 'Wendhausen']:
    site_data = wue_data[site]
    for year_idx, year in enumerate(dict_crops[site]['years']):
        crop_name = dict_crops[site]['crop'][year_idx]
        if crop_name in summer_crops:
            key_mc = f"{year}_MC"
            if key_mc in site_data:
                summer_wue_mc.append(site_data[key_mc])

avg_summer_wue_mc = np.nanmean(summer_wue_mc) if summer_wue_mc else None
print(f"Average WUE for summer crops - MC: {avg_summer_wue_mc:.2f}" if avg_summer_wue_mc else "No summer crop data found")

#%% Calculate average WUE for winter crops - MC only
# Winter crops: winter wheat, winter barley, winter rapeseed
winter_wue_mc = []

for site in ['Dornburg', 'Forst', 'Wendhausen']:
    site_data = wue_data[site]
    for year_idx, year in enumerate(dict_crops[site]['years']):
        crop_name = dict_crops[site]['crop'][year_idx]
        if crop_name in winter_crops:
            key_mc = f"{year}_MC"
            if key_mc in site_data:
                winter_wue_mc.append(site_data[key_mc])

avg_winter_wue_mc = np.nanmean(winter_wue_mc) if winter_wue_mc else None
print(f"Average WUE for winter crops - MC: {avg_winter_wue_mc:.2f}" if avg_winter_wue_mc else "No winter crop data found")

#%% Generate latex table from df_Wue
# Generate LaTeX table from df_wue with formatted values (mean ± std)
latex_lines = []
latex_lines.append(r"\begin{table}[h]")
latex_lines.append(r"\centering")
latex_lines.append(r"\caption{WUE at annual and multiannual scales for AF and MC, considering only crop growing season (Feb 15 - Nov 1).}")
latex_lines.append(r"\label{tab:wue_annual_multiannual}")
latex_lines.append(r"\begin{tabular}{lcccccccc}")
latex_lines.append(r"\hline")

# Header
latex_lines.append(r"Site & 2019 & 2020 & 2021 & 2022 & 2023 & 2024 & Multiannual \\")
latex_lines.append(r"\hline")

# Data rows
for site in sites:
    #if site == "Mariensee":
    #    continue
    
    site_data = wue_data[site]
    
    # AF row
    af_row = f"{site} AF"
    for year in range(2019, 2025):
        if f"{year}_AF" in site_data:
            val = site_data[f"{year}_AF"]
            std = site_data[f"{year}_AF_std"]
            af_row += f" & {val:.1f} $\\pm$ {std:.1f}"
        else:
            af_row += " & ---"
    
    if "Multiannual_AF" in site_data:
        af_row += f" & {site_data['Multiannual_AF']:.1f}"
    else:
        af_row += " & ---"
    
    af_row += r" \\"
    latex_lines.append(af_row)
    
    # MC row
    mc_row = f"{site} MC"
    for year in range(2019, 2025):
        if f"{year}_MC" in site_data:
            val = site_data[f"{year}_MC"]
            std = site_data[f"{year}_MC_std"]
            mc_row += f" & {val:.1f} $\\pm$ {std:.1f}"
        else:
            mc_row += " & ---"
    
    if "Multiannual_MC" in site_data:
        mc_row += f" & {site_data['Multiannual_MC']:.1f}"
    else:
        mc_row += " & ---"
    
    mc_row += r" \\"
    latex_lines.append(mc_row)

latex_lines.append(r"\hline")
latex_lines.append(r"\end{tabular}")
latex_lines.append(r"\end{table}")

latex_table = "\n".join(latex_lines)

# Save to file
with open(os.path.join(dir_fig, 'WUE_annual_multiannual.tex'), 'w') as f:
    f.write(latex_table)

#%% Correlation between fluxes and meteorlogical conditions, SPEI and soil moisture
# GAMM-style model to see effects of SPEI, soil moisture, and WUE on fluxes
weekly_gamm_frames = []
dir_gamm_results = os.path.join(dir_fig, 'gamm_results')
os.makedirs(dir_gamm_results, exist_ok=True)

site_gamm_results = {}

def predict_mixedlm_fixed_effects(result, plot_df, fixed_formula):
    if 'treatment' in plot_df.columns:
        plot_df = plot_df.copy()
        plot_df['treatment'] = pd.Categorical(plot_df['treatment'], categories=['AF', 'MC'])
    design_matrix = dmatrix(fixed_formula, plot_df, return_type='dataframe')
    design_matrix = design_matrix.reindex(columns=result.fe_params.index, fill_value=0.0)
    fitted = design_matrix.dot(result.fe_params)
    covariance = result.cov_params().loc[result.fe_params.index, result.fe_params.index]
    standard_error = np.sqrt(np.einsum('ij,jk,ik->i', design_matrix.values, covariance.values, design_matrix.values))
    return fitted, standard_error


def plot_all_sites_gamm_response_curves(site_gamm_results, output_path):
    fixed_formula = "bs(SPEI_90d, df=5, degree=3, include_intercept=False) + bs(SM, df=5, degree=3, include_intercept=False) + treatment + Tair + VPD + Rg"
    treatment_colors = {'AF': 'steelblue', 'MC': 'darkorange'}
    treatment_labels = {'AF': 'AF', 'MC': 'OC/OG'}
    response_specs = [
        {'label': 'NEE (g C m$^{-2}$)', 'label2': 'NEE', 'key': 'NEE_U50'},
        {'label': 'ET (mm)', 'label2': 'ET', 'key': 'ET_U50'},
        {'label': 'WUE (g C kg$_{H_{2}O}$)', 'label2': 'WUE', 'key': 'WUE_U50'},
    ]
    predictor_specs = [
        {'column': 'SPEI_90d', 'label': 'SPEI 90d', 'fixed_column': 'SM'},
        {'column': 'SM', 'label': 'SM 0-25 cm (%)', 'fixed_column': 'SPEI_90d'},
    ]

    site_names = [site for site in sites if site in site_gamm_results]
    if not site_names:
        print('Warning: no GAMM results available to plot.')
        return

    fig, ax = plt.subplots(len(site_names), 6, figsize=(24, 4.2 * len(site_names)), sharex='col')
    if len(site_names) == 1:
        ax = np.array([ax])

    for row_idx, site in enumerate(site_names):
        site_entry = site_gamm_results[site]
        df_site = site_entry['data']
        treatments = list(pd.Series(df_site['treatment']).astype(str).unique())
        medians = {
            'SPEI_90d': float(df_site['SPEI_90d'].median()),
            'SM': float(df_site['SM'].median()),
            'Tair': float(df_site['Tair'].median()),
            'VPD': float(df_site['VPD'].median()),
            'Rg': float(df_site['Rg'].median()),
        }

        for col_idx, predictor_spec in enumerate(predictor_specs):
            x_min = float(df_site[predictor_spec['column']].quantile(0.02))
            x_max = float(df_site[predictor_spec['column']].quantile(0.98))
            x_grid = np.linspace(x_min, x_max, 200)

            for response_offset, response_spec in enumerate(response_specs):
                axis = ax[row_idx, col_idx * 3 + response_offset]
                result = site_entry[response_spec['key']]

                for treatment in treatments:
                    plot_df = pd.DataFrame({
                        'SPEI_90d': np.full_like(x_grid, medians['SPEI_90d'], dtype=float),
                        'SM': np.full_like(x_grid, medians['SM'], dtype=float),
                        'Tair': np.full_like(x_grid, medians['Tair'], dtype=float),
                        'VPD': np.full_like(x_grid, medians['VPD'], dtype=float),
                        'Rg': np.full_like(x_grid, medians['Rg'], dtype=float),
                        'treatment': treatment,
                    })
                    plot_df[predictor_spec['column']] = x_grid
                    plot_df[predictor_spec['fixed_column']] = medians[predictor_spec['fixed_column']]

                    fitted, standard_error = predict_mixedlm_fixed_effects(result, plot_df, fixed_formula)
                    color = treatment_colors.get(str(treatment), None)
                    legend_label = treatment_labels.get(str(treatment), str(treatment))
                    axis.plot(x_grid, fitted, color=color, linewidth=2.0, label=legend_label)
                    axis.fill_between(x_grid, fitted - 1.96 * standard_error, fitted + 1.96 * standard_error, color=color, alpha=0.18)

                if row_idx == 0:
                    axis.set_title(f"{response_spec['label2']} vs {predictor_spec['label']}", fontsize=22)
                if col_idx == 0 and response_offset == 0:
                    axis.set_ylabel(site + "\n" + response_spec['label'], fontsize=22)
                else:
                    axis.set_ylabel(response_spec['label'], fontsize=22)
                if row_idx == len(site_names) - 1:
                    axis.set_xlabel(predictor_spec['label'], fontsize=22)
                axis.grid(True, alpha=0.25)
                axis.tick_params('both', labelsize=22)

    handles, labels = ax[0, 0].get_legend_handles_labels()
    fig.align_ylabels()
    fig.legend(handles, labels, loc='center right', bbox_to_anchor=(1.09, 0.5), frameon=True, fontsize=22)
    # fig.suptitle('GAMM smooth response curves across sites', fontsize=16)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"Saved GAMM response curves: {output_path}")


def export_gamm_summary_tables(site_gamm_results, csv_path, tex_path, fixed_effects_csv_path=None, treatment_summary_csv_path=None):
    summary_rows = []
    fixed_effects_rows = []
    treatment_summary_rows = []

    for site in [site_name for site_name in sites if site_name in site_gamm_results]:
        site_entry = site_gamm_results[site]
        df_site_data = site_entry['data']
        
        for response_key in ['NEE_U50', 'ET_U50', 'WUE_U50']:
            if response_key not in site_entry:
                continue

            result = site_entry[response_key]
            y_obs = np.asarray(result.model.endog, dtype=float)
            y_fit = np.asarray(result.fittedvalues, dtype=float)
            valid_mask = np.isfinite(y_obs) & np.isfinite(y_fit)

            if np.any(valid_mask):
                residuals = y_obs[valid_mask] - y_fit[valid_mask]
                rmse = float(np.sqrt(np.mean(residuals ** 2)))
                if np.std(y_obs[valid_mask]) > 0 and np.std(y_fit[valid_mask]) > 0:
                    r_squared = float(np.corrcoef(y_obs[valid_mask], y_fit[valid_mask])[0, 1] ** 2)
                else:
                    r_squared = np.nan
            else:
                rmse = np.nan
                r_squared = np.nan

            # Extract fixed effects parameters
            fe_params = result.fe_params
            fe_bse = result.bse
            
            summary_rows.append({
                'Site': site,
                'Response': response_key,
                'N': int(result.nobs),
                'logLik': float(result.llf),
                'AIC': float(result.aic),
                'BIC': float(result.bic),
                'RMSE': rmse,
                'R2_obs_fit': r_squared,
                'Converged': bool(result.converged),
            })
            
            # Export fixed effects with standard errors
            for param_name in fe_params.index:
                fixed_effects_rows.append({
                    'Site': site,
                    'Response': response_key,
                    'Parameter': param_name,
                    'Estimate': float(fe_params[param_name]),
                    'Std.Error': float(fe_bse[param_name]),
                })
            
            # Per-treatment summary (AF vs MC) with mean predictions and sample counts
            for treatment in df_site_data['treatment'].unique():
                mask_treatment = df_site_data['treatment'] == treatment
                n_obs_treat = mask_treatment.sum()
                
                # Calculate observed mean and sd for this treatment
                y_obs_treat = y_obs[mask_treatment.values]
                y_fit_treat = y_fit[mask_treatment.values]
                
                valid_treat = np.isfinite(y_obs_treat) & np.isfinite(y_fit_treat)
                if np.any(valid_treat):
                    obs_mean = float(np.mean(y_obs_treat[valid_treat]))
                    obs_sd = float(np.std(y_obs_treat[valid_treat]))
                    fit_mean = float(np.mean(y_fit_treat[valid_treat]))
                    fit_sd = float(np.std(y_fit_treat[valid_treat]))
                else:
                    obs_mean = obs_sd = fit_mean = fit_sd = np.nan
                
                treatment_summary_rows.append({
                    'Site': site,
                    'Treatment': treatment,
                    'Response': response_key,
                    'N_obs': int(n_obs_treat),
                    'Obs_Mean': obs_mean,
                    'Obs_SD': obs_sd,
                    'Fit_Mean': fit_mean,
                    'Fit_SD': fit_sd,
                })

    if not summary_rows:
        print('Warning: no GAMM fits available to summarize.')
        return

    # 1. Export overall diagnostics
    df_summary = pd.DataFrame(summary_rows)
    df_summary.sort_values(['Site', 'Response'], inplace=True)
    df_summary.to_csv(csv_path, index=False)

    formatters = {
        'logLik': lambda x: f"{x:.2f}",
        'AIC': lambda x: f"{x:.2f}",
        'BIC': lambda x: f"{x:.2f}",
        'RMSE': lambda x: f"{x:.3f}" if pd.notna(x) else 'NA',
        'R2_obs_fit': lambda x: f"{x:.3f}" if pd.notna(x) else 'NA',
    }

    latex_table = df_summary.to_latex(index=False, escape=False, formatters=formatters,
                                      caption='Weekly GAMM diagnostics by site and response variable.',
                                      label='tab:gamm_weekly_diagnostics')
    with open(tex_path, 'w') as table_file:
        table_file.write(latex_table)

    print(f"Saved GAMM summary table: {csv_path}")
    print(f"Saved GAMM summary LaTeX: {tex_path}")
    
    # 2. Export fixed effects parameters
    if fixed_effects_csv_path:
        df_fixed = pd.DataFrame(fixed_effects_rows)
        df_fixed.sort_values(['Site', 'Response', 'Parameter'], inplace=True)
        df_fixed.to_csv(fixed_effects_csv_path, index=False)
        print(f"Saved fixed effects parameters: {fixed_effects_csv_path}")
    
    # 3. Export treatment-specific summaries
    if treatment_summary_csv_path:
        df_treatment = pd.DataFrame(treatment_summary_rows)
        df_treatment.sort_values(['Site', 'Treatment', 'Response'], inplace=True)
        df_treatment.to_csv(treatment_summary_csv_path, index=False)
        print(f"Saved treatment-specific summaries: {treatment_summary_csv_path}")


def run_paired_difference_sensitivity(df_hierarchical, sites, dir_fig):
    response_columns = ['NEE_U50', 'ET_U50', 'WUE_U50']
    covariate_columns = ['SPEI_90d', 'SM', 'Tair', 'VPD', 'Rg']
    paired_records = []
    paired_result_dict = {}

    for site in sites:
        df_site = df_hierarchical[df_hierarchical['site'] == site].copy()
        if df_site.empty:
            continue

        af = df_site[df_site['treatment'] == 'AF'][['date', 'year'] + response_columns + covariate_columns].copy()
        mc = df_site[df_site['treatment'] == 'MC'][['date', 'year'] + response_columns + covariate_columns].copy()
        if af.empty or mc.empty:
            print(f"Warning: paired-difference analysis skipped for {site} because AF or MC data were missing.")
            continue

        af.rename(columns={col: f"{col}_AF" for col in response_columns + covariate_columns}, inplace=True)
        mc.rename(columns={col: f"{col}_MC" for col in response_columns + covariate_columns}, inplace=True)

        paired = pd.merge(af, mc, on='date', how='inner')
        if paired.empty:
            print(f"Warning: paired-difference analysis skipped for {site} because no common AF/MC weeks were found.")
            continue

        paired['date'] = pd.to_datetime(paired['date'])
        paired['year'] = paired['date'].dt.year.astype(int)
        for cov in covariate_columns:
            paired[f'{cov}_pairmean'] = paired[[f'{cov}_AF', f'{cov}_MC']].mean(axis=1)

        for response in response_columns:
            paired[f'delta_{response}'] = paired[f'{response}_AF'] - paired[f'{response}_MC']

        paired_result_dict[site] = {}
        for response in response_columns:
            delta_col = f'delta_{response}'
            model_df = paired[['date', 'year', delta_col] + [f'{cov}_pairmean' for cov in covariate_columns]].copy()
            model_df.rename(columns={
                'SPEI_90d_pairmean': 'SPEI_90d',
                'SM_pairmean': 'SM',
                'Tair_pairmean': 'Tair',
                'VPD_pairmean': 'VPD',
                'Rg_pairmean': 'Rg',
            }, inplace=True)
            model_df = model_df.dropna()

            if len(model_df) < 20:
                print(f"Warning: paired-difference model skipped for {site} {response} due to insufficient paired observations ({len(model_df)}).")
                continue

            try:
                delta_formula = f"{delta_col} ~ bs(SPEI_90d, df=5, degree=3, include_intercept=False) + bs(SM, df=5, degree=3, include_intercept=False) + Tair + VPD + Rg"
                delta_model = smf.mixedlm(
                    delta_formula,
                    data=model_df,
                    groups=model_df['year'],
                    re_formula='1'
                )
                delta_result = delta_model.fit(method='cg', reml=True, maxiter=500, disp=False)
                paired_result_dict[site][response] = {'result': delta_result, 'data': model_df}
                print(f"\nPaired-difference GAMM for {site} {response} (AF-MC)")
                print(delta_result.summary())
            except Exception as exc:
                print(f"Warning: paired-difference model failed for {site} {response}: {exc}")

            export_slice = model_df.copy()
            export_slice.insert(0, 'Response', response)
            export_slice.insert(0, 'Site', site)
            export_slice.rename(columns={delta_col: 'Delta_AF_minus_MC'}, inplace=True)
            paired_records.append(export_slice)

    if paired_records:
        df_paired_export = pd.concat(paired_records, axis=0, ignore_index=True)
        df_paired_export.to_csv(os.path.join(dir_fig, 'gamm_paired_input_AF_minus_MC.csv'), index=False)
        print(f"Saved paired AF-MC input table: {os.path.join(dir_fig, 'gamm_paired_input_AF_minus_MC.csv')}")

    return paired_result_dict


def export_paired_difference_summaries(paired_result_dict, dir_fig):
    summary_rows = []
    fixed_effects_rows = []

    for site, site_results in paired_result_dict.items():
        for response, result_bundle in site_results.items():
            result = result_bundle['result']
            model_df = result_bundle['data']
            y_obs = np.asarray(result.model.endog, dtype=float)
            y_fit = np.asarray(result.fittedvalues, dtype=float)
            valid_mask = np.isfinite(y_obs) & np.isfinite(y_fit)

            if np.any(valid_mask):
                residuals = y_obs[valid_mask] - y_fit[valid_mask]
                rmse = float(np.sqrt(np.mean(residuals ** 2)))
                if np.std(y_obs[valid_mask]) > 0 and np.std(y_fit[valid_mask]) > 0:
                    r_squared = float(np.corrcoef(y_obs[valid_mask], y_fit[valid_mask])[0, 1] ** 2)
                else:
                    r_squared = np.nan
            else:
                rmse = np.nan
                r_squared = np.nan

            summary_rows.append({
                'Site': site,
                'Response': response,
                'Delta': 'AF_minus_MC',
                'N': int(result.nobs),
                'N_years': int(model_df['year'].nunique()),
                'logLik': float(result.llf),
                'AIC': float(result.aic),
                'BIC': float(result.bic),
                'RMSE': rmse,
                'R2_obs_fit': r_squared,
                'Converged': bool(result.converged),
            })

            fe_bse = result.bse
            fe_pvalues = result.pvalues
            for param_name, estimate in result.fe_params.items():
                fixed_effects_rows.append({
                    'Site': site,
                    'Response': response,
                    'Delta': 'AF_minus_MC',
                    'Parameter': param_name,
                    'Estimate': float(estimate),
                    'Std.Error': float(fe_bse[param_name]) if param_name in fe_bse.index else np.nan,
                    'P_value': float(fe_pvalues[param_name]) if param_name in fe_pvalues.index else np.nan,
                })

    if not summary_rows:
        print('Warning: no paired-difference GAMM models were fit successfully.')
        return

    df_summary = pd.DataFrame(summary_rows).sort_values(['Site', 'Response'])
    df_summary.to_csv(os.path.join(dir_fig, 'gamm_paired_AF_minus_MC_summary.csv'), index=False)

    formatters = {
        'logLik': lambda x: f"{x:.2f}",
        'AIC': lambda x: f"{x:.2f}",
        'BIC': lambda x: f"{x:.2f}",
        'RMSE': lambda x: f"{x:.3f}" if pd.notna(x) else 'NA',
        'R2_obs_fit': lambda x: f"{x:.3f}" if pd.notna(x) else 'NA',
    }

    paired_latex = df_summary.to_latex(
        index=False,
        escape=False,
        formatters=formatters,
        caption='Paired-difference GAMM diagnostics for AF-MC by site and response variable.',
        label='tab:gamm_paired_af_mc_diagnostics'
    )
    with open(os.path.join(dir_fig, 'gamm_paired_AF_minus_MC_summary.tex'), 'w') as table_file:
        table_file.write(paired_latex)

    df_fixed = pd.DataFrame(fixed_effects_rows).sort_values(['Site', 'Response', 'Parameter'])
    df_fixed.to_csv(os.path.join(dir_fig, 'gamm_paired_AF_minus_MC_fixed_effects.csv'), index=False)

    print(f"Saved paired AF-MC GAMM summary: {os.path.join(dir_fig, 'gamm_paired_AF_minus_MC_summary.csv')}")
    print(f"Saved paired AF-MC GAMM LaTeX: {os.path.join(dir_fig, 'gamm_paired_AF_minus_MC_summary.tex')}")
    print(f"Saved paired AF-MC fixed effects: {os.path.join(dir_fig, 'gamm_paired_AF_minus_MC_fixed_effects.csv')}")


def export_paired_difference_prediction_curves(paired_result_dict, dir_fig):
    fixed_formula_rhs = "bs(SPEI_90d, df=5, degree=3, include_intercept=False) + bs(SM, df=5, degree=3, include_intercept=False) + Tair + VPD + Rg"
    predictor_specs = [
        {'column': 'SPEI_90d', 'fixed_column': 'SM'},
        {'column': 'SM', 'fixed_column': 'SPEI_90d'},
    ]
    curve_rows = []

    for site, site_results in paired_result_dict.items():
        for response, result_bundle in site_results.items():
            result = result_bundle['result']
            model_df = result_bundle['data']

            medians = {
                'SPEI_90d': float(model_df['SPEI_90d'].median()),
                'SM': float(model_df['SM'].median()),
                'Tair': float(model_df['Tair'].median()),
                'VPD': float(model_df['VPD'].median()),
                'Rg': float(model_df['Rg'].median()),
            }

            for predictor_spec in predictor_specs:
                x_min = float(model_df[predictor_spec['column']].quantile(0.02))
                x_max = float(model_df[predictor_spec['column']].quantile(0.98))
                x_grid = np.linspace(x_min, x_max, 200)

                pred_df = pd.DataFrame({
                    'SPEI_90d': np.full_like(x_grid, medians['SPEI_90d'], dtype=float),
                    'SM': np.full_like(x_grid, medians['SM'], dtype=float),
                    'Tair': np.full_like(x_grid, medians['Tair'], dtype=float),
                    'VPD': np.full_like(x_grid, medians['VPD'], dtype=float),
                    'Rg': np.full_like(x_grid, medians['Rg'], dtype=float),
                })
                pred_df[predictor_spec['column']] = x_grid
                pred_df[predictor_spec['fixed_column']] = medians[predictor_spec['fixed_column']]

                design_matrix = dmatrix(fixed_formula_rhs, pred_df, return_type='dataframe')
                design_matrix = design_matrix.reindex(columns=result.fe_params.index, fill_value=0.0)
                fitted = design_matrix.dot(result.fe_params)
                covariance = result.cov_params().loc[result.fe_params.index, result.fe_params.index]
                standard_error = np.sqrt(np.einsum('ij,jk,ik->i', design_matrix.values, covariance.values, design_matrix.values))

                curve_df = pd.DataFrame({
                    'Site': site,
                    'Response': response,
                    'Predictor': predictor_spec['column'],
                    'Predictor_value': x_grid,
                    'Delta_predicted': fitted,
                    'Delta_ci_lower_95': fitted - 1.96 * standard_error,
                    'Delta_ci_upper_95': fitted + 1.96 * standard_error,
                    'SPEI_90d_fixed': medians['SPEI_90d'],
                    'SM_fixed': medians['SM'],
                    'Tair_fixed': medians['Tair'],
                    'VPD_fixed': medians['VPD'],
                    'Rg_fixed': medians['Rg'],
                })
                curve_rows.append(curve_df)

    if not curve_rows:
        print('Warning: no paired-difference prediction curves could be exported.')
        return

    df_curves = pd.concat(curve_rows, axis=0, ignore_index=True)
    df_curves.to_csv(os.path.join(dir_fig, 'gamm_paired_AF_minus_MC_prediction_curves.csv'), index=False)
    print(f"Saved paired AF-MC prediction curves: {os.path.join(dir_fig, 'gamm_paired_AF_minus_MC_prediction_curves.csv')}")


def export_gamm_vs_paired_agreement(site_gamm_results, paired_result_dict, dir_fig):
    fixed_formula_original = "bs(SPEI_90d, df=5, degree=3, include_intercept=False) + bs(SM, df=5, degree=3, include_intercept=False) + treatment + Tair + VPD + Rg"
    fixed_formula_paired_rhs = "bs(SPEI_90d, df=5, degree=3, include_intercept=False) + bs(SM, df=5, degree=3, include_intercept=False) + Tair + VPD + Rg"
    predictor_specs = [
        {'column': 'SPEI_90d', 'fixed_column': 'SM'},
        {'column': 'SM', 'fixed_column': 'SPEI_90d'},
    ]

    detailed_rows = []
    summary_rows = []

    common_sites = [site for site in sites if site in site_gamm_results and site in paired_result_dict]
    for site in common_sites:
        original_site = site_gamm_results[site]
        paired_site = paired_result_dict[site]
        df_original_site = original_site['data']

        medians = {
            'SPEI_90d': float(df_original_site['SPEI_90d'].median()),
            'SM': float(df_original_site['SM'].median()),
            'Tair': float(df_original_site['Tair'].median()),
            'VPD': float(df_original_site['VPD'].median()),
            'Rg': float(df_original_site['Rg'].median()),
        }

        for response in ['NEE_U50', 'ET_U50', 'WUE_U50']:
            if response not in original_site or response not in paired_site:
                continue

            original_result = original_site[response]
            paired_result = paired_site[response]['result']
            paired_data = paired_site[response]['data']

            for predictor_spec in predictor_specs:
                x_min = max(
                    float(df_original_site[predictor_spec['column']].quantile(0.02)),
                    float(paired_data[predictor_spec['column']].quantile(0.02))
                )
                x_max = min(
                    float(df_original_site[predictor_spec['column']].quantile(0.98)),
                    float(paired_data[predictor_spec['column']].quantile(0.98))
                )
                if not np.isfinite(x_min) or not np.isfinite(x_max) or x_max <= x_min:
                    continue

                x_grid = np.linspace(x_min, x_max, 200)

                original_af = pd.DataFrame({
                    'SPEI_90d': np.full_like(x_grid, medians['SPEI_90d'], dtype=float),
                    'SM': np.full_like(x_grid, medians['SM'], dtype=float),
                    'Tair': np.full_like(x_grid, medians['Tair'], dtype=float),
                    'VPD': np.full_like(x_grid, medians['VPD'], dtype=float),
                    'Rg': np.full_like(x_grid, medians['Rg'], dtype=float),
                    'treatment': 'AF',
                })
                original_mc = original_af.copy()
                original_mc['treatment'] = 'MC'
                original_af[predictor_spec['column']] = x_grid
                original_mc[predictor_spec['column']] = x_grid
                original_af[predictor_spec['fixed_column']] = medians[predictor_spec['fixed_column']]
                original_mc[predictor_spec['fixed_column']] = medians[predictor_spec['fixed_column']]

                original_fit_af, _ = predict_mixedlm_fixed_effects(original_result, original_af, fixed_formula_original)
                original_fit_mc, _ = predict_mixedlm_fixed_effects(original_result, original_mc, fixed_formula_original)
                delta_original = np.asarray(original_fit_af - original_fit_mc, dtype=float)

                paired_pred_df = pd.DataFrame({
                    'SPEI_90d': np.full_like(x_grid, medians['SPEI_90d'], dtype=float),
                    'SM': np.full_like(x_grid, medians['SM'], dtype=float),
                    'Tair': np.full_like(x_grid, medians['Tair'], dtype=float),
                    'VPD': np.full_like(x_grid, medians['VPD'], dtype=float),
                    'Rg': np.full_like(x_grid, medians['Rg'], dtype=float),
                })
                paired_pred_df[predictor_spec['column']] = x_grid
                paired_pred_df[predictor_spec['fixed_column']] = medians[predictor_spec['fixed_column']]
                paired_dm = dmatrix(fixed_formula_paired_rhs, paired_pred_df, return_type='dataframe')
                paired_dm = paired_dm.reindex(columns=paired_result.fe_params.index, fill_value=0.0)
                delta_paired = np.asarray(paired_dm.dot(paired_result.fe_params), dtype=float)

                valid_mask = np.isfinite(delta_original) & np.isfinite(delta_paired)
                if not np.any(valid_mask):
                    continue

                x_valid = x_grid[valid_mask]
                d_orig = delta_original[valid_mask]
                d_pair = delta_paired[valid_mask]
                diff = d_orig - d_pair

                if len(d_orig) > 1 and np.std(d_orig) > 0 and np.std(d_pair) > 0:
                    pearson_r = float(np.corrcoef(d_orig, d_pair)[0, 1])
                else:
                    pearson_r = np.nan

                sign_orig = np.sign(np.nanmean(d_orig))
                sign_pair = np.sign(np.nanmean(d_pair))
                direction_agreement = bool(sign_orig == sign_pair)
                if sign_orig == 0 or sign_pair == 0:
                    direction_agreement = False

                summary_rows.append({
                    'Site': site,
                    'Response': response,
                    'Predictor': predictor_spec['column'],
                    'N_grid': int(len(d_orig)),
                    'Pearson_r': pearson_r,
                    'MAE_delta': float(np.nanmean(np.abs(diff))),
                    'RMSE_delta': float(np.sqrt(np.nanmean(diff ** 2))),
                    'Mean_delta_original': float(np.nanmean(d_orig)),
                    'Mean_delta_paired': float(np.nanmean(d_pair)),
                    'Direction_agreement': direction_agreement,
                })

                detail_df = pd.DataFrame({
                    'Site': site,
                    'Response': response,
                    'Predictor': predictor_spec['column'],
                    'Predictor_value': x_valid,
                    'Delta_original_AF_minus_MC': d_orig,
                    'Delta_paired_AF_minus_MC': d_pair,
                    'Delta_difference_original_minus_paired': diff,
                })
                detailed_rows.append(detail_df)

    if not summary_rows:
        print('Warning: GAMM vs paired comparison could not be exported (no overlapping successful models).')
        return

    df_summary = pd.DataFrame(summary_rows).sort_values(['Site', 'Response', 'Predictor'])
    df_summary.to_csv(os.path.join(dir_fig, 'gamm_vs_paired_agreement_summary.csv'), index=False)
    df_detail = pd.concat(detailed_rows, axis=0, ignore_index=True)
    df_detail.to_csv(os.path.join(dir_fig, 'gamm_vs_paired_agreement_curves.csv'), index=False)

    # Plot curve overlays so agreement/disagreement can be inspected visually.
    response_order = ['NEE_U50', 'ET_U50', 'WUE_U50']
    response_labels = {
        'NEE_U50': 'NEE',
        'ET_U50': 'ET',
        'WUE_U50': 'WUE',
    }
    predictor_order = ['SPEI_90d', 'SM']
    predictor_labels = {
        'SPEI_90d': 'SPEI 90d',
        'SM': 'SM 0-25 cm (%)',
    }

    site_with_curves = [site for site in sites if site in df_detail['Site'].unique()]
    if site_with_curves:
        fig, ax = plt.subplots(len(site_with_curves), 6, figsize=(25, 4.0 * len(site_with_curves)), sharex='col')
        if len(site_with_curves) == 1:
            ax = np.array([ax])

        for row_idx, site in enumerate(site_with_curves):
            for pred_idx, predictor in enumerate(predictor_order):
                for resp_idx, response in enumerate(response_order):
                    axis = ax[row_idx, pred_idx * 3 + resp_idx]
                    panel = df_detail[
                        (df_detail['Site'] == site)
                        & (df_detail['Predictor'] == predictor)
                        & (df_detail['Response'] == response)
                    ]

                    if panel.empty:
                        axis.text(0.5, 0.5, 'No overlap', transform=axis.transAxes,
                                  ha='center', va='center', fontsize=12)
                        axis.set_xticks([])
                        axis.set_yticks([])
                        continue

                    axis.plot(panel['Predictor_value'], panel['Delta_original_AF_minus_MC'],
                              color='steelblue', linewidth=2.2, label='Original GAMM')
                    axis.plot(panel['Predictor_value'], panel['Delta_paired_AF_minus_MC'],
                              color='darkorange', linewidth=2.2, linestyle='--', label='Paired GAMM')
                    axis.axhline(0.0, color='black', linestyle=':', linewidth=1.3, alpha=0.8)
                    axis.grid(True, alpha=0.25)
                    axis.tick_params('both', labelsize=16)

                    if row_idx == 0:
                        axis.set_title(f"{response_labels[response]} vs {predictor_labels[predictor]}", fontsize=17)
                    if pred_idx == 0 and resp_idx == 0:
                        axis.set_ylabel(f"{site}\nΔ(AF-MC)", fontsize=17)
                    else:
                        axis.set_ylabel('Δ(AF-MC)', fontsize=17)
                    if row_idx == len(site_with_curves) - 1:
                        axis.set_xlabel(predictor_labels[predictor], fontsize=17)

        handles, labels = ax[0, 0].get_legend_handles_labels()
        fig.align_ylabels()
        fig.legend(handles, labels, loc='center right', bbox_to_anchor=(1.03, 0.5), frameon=True, fontsize=16)
        fig.tight_layout()
        fig.savefig(os.path.join(dir_fig, 'gamm_vs_paired_curve_comparison.png'), bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"Saved GAMM vs paired comparison figure: {os.path.join(dir_fig, 'gamm_vs_paired_curve_comparison.png')}")

    print(f"Saved GAMM vs paired agreement summary: {os.path.join(dir_fig, 'gamm_vs_paired_agreement_summary.csv')}")
    print(f"Saved GAMM vs paired agreement curves: {os.path.join(dir_fig, 'gamm_vs_paired_agreement_curves.csv')}")

if True:
    for site in sites:
        df_af = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_AF.csv"))
        df_mc = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_MC.csv"))

        df_af_weekly = df_af.resample('W').agg({
            'NEE_U50': 'sum',
            'ET_U50': 'sum',
            'GPP_NT_U50': 'sum',
            'GPP_DT_U50': 'sum',
            'Tair': 'mean',
            'VPD': 'mean',
            'Rg': 'sum',
        })
        df_mc_weekly = df_mc.resample('W').agg({
            'NEE_U50': 'sum',
            'ET_U50': 'sum',
            'GPP_NT_U50': 'sum',
            'GPP_DT_U50': 'sum',
            'Tair': 'mean',
            'VPD': 'mean',
            'Rg': 'sum',
        })

        df_af_weekly["NEE_U50"] *= 1800 * 1e-6
        df_mc_weekly["NEE_U50"] *= 1800 * 1e-6
        df_af_weekly["WUE_U50"] = (((df_af_weekly['GPP_NT_U50'] + df_af_weekly['GPP_DT_U50']) / 2) * 1800 * 1e-6 * 12) / df_af_weekly['ET_U50']
        df_mc_weekly["WUE_U50"] = (((df_mc_weekly['GPP_NT_U50'] + df_mc_weekly['GPP_DT_U50']) / 2) * 1800 * 1e-6 * 12) / df_mc_weekly['ET_U50']

        df_spei = pd.read_csv(os.path.join(dir_spei, f"{site}_meteo_drought_indices_19500101_20251029.csv"), index_col="date", parse_dates=True)
        df_spei.index = pd.to_datetime(df_spei.index, format='%d/%m/%Y', dayfirst=True)
        df_spei = df_spei[["SM_0_25cm_runmean14", "SPEI_30d", "SPEI_90d", "SPEI_365d"]]
        df_spei.rename(columns={"SM_0_25cm_runmean14": "SM"}, inplace=True)
        df_spei_weekly = df_spei.resample('W').mean()

        if site == 'Mariensee':
            df_spei_weekly = df_spei_weekly.loc[:pd.to_datetime('2022-01-01')]

        df_af_weekly = pd.concat([df_af_weekly, df_spei_weekly], axis=1).loc[pd.to_datetime('2019-01-01'):]
        df_mc_weekly = pd.concat([df_mc_weekly, df_spei_weekly], axis=1).loc[pd.to_datetime('2019-01-01'):]

        for treatment, df_weekly in [('AF', df_af_weekly), ('MC', df_mc_weekly)]:
            # Keep only growing-season weeks to avoid off-season WUE artifacts.
            season_mask = pd.Series(False, index=df_weekly.index)
            for year in range(df_weekly.index.min().year, df_weekly.index.max().year + 1):
                start = pd.Timestamp(f"{year}-02-15")
                end = pd.Timestamp(f"{year}-11-01 23:59:59")
                season_mask |= (df_weekly.index >= start) & (df_weekly.index <= end)

            df_weekly_gs = df_weekly.loc[season_mask]
            df_model = df_weekly_gs[['NEE_U50', 'ET_U50', 'WUE_U50', 'SPEI_90d', 'SM', 'Tair', 'VPD', 'Rg']].copy()
            df_model['site'] = site
            df_model['treatment'] = treatment
            df_model['year'] = df_weekly_gs.index.year
            df_model['date'] = df_weekly_gs.index
            weekly_gamm_frames.append(df_model)

    df_hierarchical = pd.concat(weekly_gamm_frames, axis=0, ignore_index=True)
    df_hierarchical = df_hierarchical.dropna(subset=['NEE_U50', 'ET_U50', 'WUE_U50', 'SPEI_90d', 'SM', 'Tair', 'VPD', 'Rg'])

    if not df_hierarchical.empty:
        df_hierarchical['site'] = df_hierarchical['site'].astype('category')
        df_hierarchical['treatment'] = df_hierarchical['treatment'].astype('category')
        df_hierarchical['year'] = df_hierarchical['year'].astype('category')

        # Fit one GAMM-style model per site on weekly aggregates, using year as the random intercept within each site.
        for site in sites:
            df_site = df_hierarchical[df_hierarchical['site'] == site].copy()

            if df_site.empty:
                print(f"Warning: weekly GAMM skipped for {site} because no complete observations were available.")
                continue

            try:
                # if site=='Mariensee':
                #     nee_model = smf.mixedlm(
                #     "NEE_U50 ~ bs(SPEI_90d, df=3, degree=3, include_intercept=False) + bs(SM, df=3, degree=3, include_intercept=False) + treatment + Tair + VPD + Rg",
                #     data=df_site,
                #     groups=df_site["year"],
                #     re_formula="1"
                # )
                #     nee_result = nee_model.fit(method='cg', reml=True, maxiter=2000, disp=False)
                # else:
                nee_model = smf.mixedlm(
                    "NEE_U50 ~ bs(SPEI_90d, df=5, degree=3, include_intercept=False) + bs(SM, df=5, degree=3, include_intercept=False) + treatment + Tair + VPD + Rg",
                    data=df_site,
                    groups=df_site["year"],
                    re_formula="1"
                )
                nee_result = nee_model.fit(method='cg', reml=True, maxiter=500, disp=False)
                print(f"\nWeekly GAMM-style model for NEE_U50 at {site}")
                print(nee_result.summary())

                et_model = smf.mixedlm(
                    "ET_U50 ~ bs(SPEI_90d, df=5, degree=3, include_intercept=False) + bs(SM, df=5, degree=3, include_intercept=False) + treatment + Tair + VPD + Rg",
                    data=df_site,
                    groups=df_site["year"],
                    re_formula="1"
                )
                et_result = et_model.fit(method='cg', reml=True, maxiter=500, disp=False)
                print(f"\nWeekly GAMM-style model for ET_U50 at {site}")
                print(et_result.summary())

                wue_model = smf.mixedlm(
                    "WUE_U50 ~ bs(SPEI_90d, df=5, degree=3, include_intercept=False) + bs(SM, df=5, degree=3, include_intercept=False) + treatment + Tair + VPD + Rg",
                    data=df_site,
                    groups=df_site["year"],
                    re_formula="1"
                )
                wue_result = wue_model.fit(method='cg', reml=True, maxiter=500, disp=False)
                print(f"\nWeekly GAMM-style model for WUE_U50 at {site}")
                print(wue_result.summary())

                site_gamm_results[site] = {
                    'NEE_U50': nee_result,
                    'ET_U50': et_result,
                    'WUE_U50': wue_result,
                    'data': df_site,
                }
            except Exception as exc:
                print(f"Warning: weekly GAMM for {site} could not be fit: {exc}")
    else:
        print("Warning: weekly GAMM analysis skipped because no complete observations were available.")
else:
    print("Warning: weekly GAMM analysis could not be assembled.")

if site_gamm_results:
    plot_all_sites_gamm_response_curves(site_gamm_results, os.path.join(dir_gamm_results, 'gamm_response_curves_all_sites.png'))
    export_gamm_summary_tables(
        site_gamm_results,
        os.path.join(dir_gamm_results, 'gamm_weekly_summary.csv'),
        os.path.join(dir_gamm_results, 'gamm_weekly_summary.tex'),
        fixed_effects_csv_path=os.path.join(dir_gamm_results, 'gamm_weekly_fixed_effects.csv'),
        treatment_summary_csv_path=os.path.join(dir_gamm_results, 'gamm_weekly_treatment_summary.csv')
    )

if 'df_hierarchical' in locals() and not df_hierarchical.empty:
    paired_difference_results = run_paired_difference_sensitivity(df_hierarchical, sites, dir_gamm_results)
    if paired_difference_results:
        export_paired_difference_summaries(paired_difference_results, dir_gamm_results)
        export_paired_difference_prediction_curves(paired_difference_results, dir_gamm_results)
        if site_gamm_results:
            export_gamm_vs_paired_agreement(site_gamm_results, paired_difference_results, dir_gamm_results)

#%% Meteorological data plot.
fig, ax = plt.subplots(6, 1, figsize=(16, 12))

meteo_vars = [
    {'var': 'Rg', 'label': 'R$_{G}$ (MJ m$^{-2}$)', 'color_idx': 0},
    {'var': 'Tair', 'label': 'TA (°C)', 'color_idx': 1},
    {'var': 'VPD', 'label': 'VPD (kPa)', 'color_idx': 2},
    {'var': 'Rain_Tot', 'label': 'P (mm)', 'color_idx': 3},
    {'var': 'SPEI_90d', 'label': 'SPEI 90-day', 'color_idx': 4},
    {'var': 'SM', 'label': 'SM (0-25 cm)', 'color_idx': 5}
]

# Colorblind-friendly palette (Okabe-Ito)
cb_colors = cm.vik(np.linspace(0, 1, len(sites)))

# Create legend handles manually
legend_elements = [Line2D([0], [0], color=cb_colors[i], lw=2, label=sites[i]) for i in range(len(sites))]

for idx, var_dict in enumerate(meteo_vars):
    var_name = var_dict['var']
    label = var_dict['label']
    
    for site_idx, site in enumerate(sites):
        df_mc = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_MC.csv"))
        df_ppt = pd.read_csv(os.path.join(dir_ppt, f"{site}_AF_ppt_filled.csv"), index_col="Time", parse_dates=True)
        df_ppt.index = pd.to_datetime(df_ppt.index, format='%d/%m/%Y', dayfirst=True)
        
        df_mc["Rg"] *= 1800*1e-6
        
        df_mc_weekly = df_mc.resample('W').agg({
            'Rg': 'sum',
            'Tair': 'mean', 'RH': 'mean', 'VPD': 'mean',
            'WS': 'mean'
        })
        df_ppt_monthly = df_ppt.resample('M').sum()
        
        df_spei = pd.read_csv(os.path.join(dir_spei, f"{site}_meteo_drought_indices_19500101_20251029.csv"), index_col="date", parse_dates=True)
        df_spei.index = pd.to_datetime(df_spei.index, format='%d/%m/%Y', dayfirst=True)
        df_spei = df_spei[["SM_0_25cm_runmean14","SPEI_30d","SPEI_90d","SPEI_365d"]]
        df_spei.rename(columns={"SM_0_25cm_runmean14": "SM"}, inplace=True)
        df_spei_weekly = df_spei.resample('W').mean()
        
        if site=='Mariensee':
            df_spei_weekly = df_spei_weekly.loc[:pd.to_datetime('2022-01-01')]
        
        df_mc_weekly = pd.concat([df_mc_weekly, df_spei_weekly], axis=1).loc[pd.to_datetime('2019-01-01'):]
        
        if var_name == 'Rain_Tot':
            ax[idx].bar(df_ppt_monthly.index + pd.Timedelta(days=site_idx*5), 
                df_ppt_monthly[var_name], 
                width=5, color=cb_colors[site_idx], alpha=0.7)
        else:
            ax[idx].plot(df_mc_weekly.index, df_mc_weekly[var_name], 
                        color=cb_colors[site_idx], linewidth=2, alpha=0.8)
    
    ax[idx].set_ylabel(label, fontsize=16)
    ax[idx].set_xlim(pd.Timestamp("2019-05-01"), pd.Timestamp("2024-10-31"))
    ax[idx].tick_params(axis='both', labelsize=16)
    ax[idx].grid(True, alpha=0.3)
    
    if idx < len(meteo_vars) - 1:
        ax[idx].set_xticklabels([])
    
    # if idx == 0:
        # ax[idx].legend(handles=legend_elements, loc='upper left', fontsize=16, ncol=1)

fig.legend(handles=legend_elements, loc='center right', bbox_to_anchor=(1.15, 0.5), fontsize=16, ncol=1)

fig.align_ylabels()
fig.supxlabel('Date (yyyy)', fontsize=16)
fig.tight_layout()
fig.savefig(os.path.join(dir_fig, 'meteo_panel.png'), bbox_inches='tight', dpi=300)
plt.close(fig)

#%%
# for mode in ["measured_30min", "gapfilled"]:
#     if mode == "measured":
#         df_mc_copy = df_mc[(df_mc['NEE_U50_f.QC_gp'] == 0) & (df_mc['LE_U50_f.QC_gp'] == 0)]
#     else:
#         df_mc_copy = df_mc
#     addition = mode
#     for target in ace_targets:
#         mu_ec = np.mean(df_mc_copy[target])
#         sigma_ec = np.std(df_mc_copy[target])
#         result = run_ace_analysis(df_mc_copy, site, 'MC', target, ace_predictors, mode)
#         if result:
#             result_dict, phi_target, sum_phi_predictors, data, phi_predictors, f_ace = result
#             ace_results.append(result_dict)
#             print(f"    {target}: r={result_dict['maximal_correlation']:.4f}, R²={result_dict['r_squared']:.4f}, n={result_dict['n_samples']}")
#             # Create plot of sum of predictors vs response
#             create_ace_plot(phi_target, sum_phi_predictors, f_ace, site, 'MC', target, 
#                         result_dict['maximal_correlation'], result_dict['r_squared'])
#             # Create plot of individual predictors
#             create_ace_predictor_plots(data, phi_predictors, ace_predictors, site, 'MC', target, addition)

#%% ACE analysis: drivers of NEE and ET (at daily scale) using ace_main.py functions
# ACE functions and imports
import sys
sys.path.insert(0, r"C:\Users\José Ángel CR\Desktop\PostDoc_Granada\Papers\Paper_WUE_agroforestry_4th_PhD_paper\ace_main")

try:
    from ace_main import ace, win, cef
    ace_available = True
    print("ACE functions successfully imported from ace_main.py")
except Exception as exc:
    ace_available = False
    print(f"Warning: ACE functions not available: {exc}")

# ACE parameters
ace_predictors = ["Rg", "Tair", "VPD", "WS", "Ustar", "Rn"] #, "SM"]
ace_targets = ["NEE_U50", "ET_U50"]
ace_results = []
ace_transforms_all = []

# ACE algorithm parameters
wl = 5  # smoothing kernel half-width
oi = 100  # max outer iterations
ii = 10  # max inner iterations
ocrit = 10 * np.finfo(float).eps  # outer convergence criterion
icrit = 1e-4  # inner convergence criterion

def run_ace_analysis(df, site, orientation, target_col, predictors, mode):
    """
    Apply ACE algorithm to model relationship between target and predictors.
    
    Parameters
    ----------
    df_daily : DataFrame
        Daily aggregated data
    site : str
        Site name
    orientation : str
        'AF' or 'MC'
    target_col : str
        Target variable (NEE_U50 or ET_U50)
    predictors : list
        Predictor variable names [Rg, Tair, VPD, SM]
    mu_ec : float
        Mean of error correction (default 0.5)
    sigma_ec : float
        Standard deviation of error correction (default 0.5)
    
    Returns
    -------
    tuple or None
        (result_dict, phi_target, sum_phi_predictors) or None if analysis fails
    """
    if not ace_available:
        return None
    
    # Prepare data
    needed_cols = [target_col] + predictors
    data = df[needed_cols].dropna()
    
    # THIS NEEDS TO BE CHANGED!!!
    if mode=="measured_30min" or mode=="gapfilled_30min":
        mu_ec = np.mean(df[target_col])
        sigma_ec = np.std(df[target_col])
    elif mode=="daily":
#        mu_ec = df_af_copy['NEE_U50'].mean()
#        sigma_ec = df_af_copy['NEE_U50'].std()
        mu_ec = np.mean(df[target_col])
        sigma_ec = np.std(df[target_col])
    # UPDATE THIS PROPERLY!!!

    if len(data) < 50:
        print(f"  ACE skipped for {site}_{orientation}_{target_col}: only {len(data)} valid samples (need ≥50)")
        return None
    
    n_samples = len(data)
    n_predictors = len(predictors)
    
    # Build data matrix: [target, predictor1, predictor2, predictor3, predictor4]
    x_data = np.vstack([data[target_col].values] + [data[pred].values for pred in predictors])
    
    try:
        # Run ACE algorithm
        psi, phi, f_ace = ace(x_data, n_samples, n_predictors, wl, oi, ii, ocrit, icrit, mu_ec, sigma_ec,
                       shol=False, shil=False)
        
        # Extract transformations
        phi_target = phi[0, :]  # Target transformation
        phi_predictors = phi[1:, :]  # Predictor transformations
        
        # Calculate sum of predictor transformations
        sum_phi_predictors = np.sum(phi_predictors, axis=0)
        
        # Store results
        result = {
            'Site': site,
            'Orientation': orientation,
            'Target': target_col,
            'n_samples': n_samples,
            'maximal_correlation': psi,
            'r_squared': psi ** 2
        }
        
        # Store detailed transformations
        for i, pred in enumerate(predictors):
            for j in range(n_samples):
                ace_transforms_all.append({
                    'Site': site,
                    'Orientation': orientation,
                    'Target': target_col,
                    'Predictor': pred,
                    'Predictor_original': data[pred].iloc[j],
                    'Predictor_transformed': phi_predictors[i, j],
                    'Target_original': data[target_col].iloc[j],
                    'Target_transformed': phi_target[j],
                    'Sum_predictors_transformed': sum_phi_predictors[j]
                })
        
        return result, phi_target, sum_phi_predictors, data, phi_predictors, f_ace
        
    except Exception as e:
        print(f"  Error in ACE for {site}_{orientation}_{target_col}: {e}")
        return None

def create_ace_plot(phi_target, sum_phi_predictors, f_ace, site, orientation, target_col, correlation, r_squared, addition, period, folder, comb, comb_add=False):
    """
    Create scatter plot showing relationship between response transformation and sum of predictor transformations.
    
    Parameters
    ----------
    phi_target : array
        Transformed response variable
    sum_phi_predictors : array
        Sum of transformed predictor variables
    site : str
        Site name
    orientation : str
        'AF' or 'MC'
    target_col : str
        Target variable name
    correlation : float
        Maximal correlation coefficient
    r_squared : float
        R² value
    period : str
        Period name (e.g., 'all_years', 'growing_season')
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Scatter plot
    ax.scatter(phi_target, sum_phi_predictors, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    
    # Add regression line
    z = np.polyfit(phi_target, sum_phi_predictors, 1)
    p = np.poly1d(z)
    x_line = np.linspace(phi_target.min(), phi_target.max(), 100)
    ax.plot(x_line, p(x_line), "r--", linewidth=2.5, label=f'Fit: y={z[0]:.3f}x+{z[1]:.3f}')
    
    # Labels and title
    ax.set_xlabel(r'$\Phi_0$ (Response Transformation)', fontsize=13, fontweight='bold')
    ax.set_ylabel(r'$\sum \Phi_i$ (Sum of Predictor Transformations)', fontsize=13, fontweight='bold')
    title = f'{site} ({orientation}) - {target_col}\n'
    title += f'Correlation: r={correlation:.4f}, R²={r_squared:.4f}'
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=12, loc='best')
    
    fig.tight_layout()
    
    # Save figure
    if comb_add==True:
        filename = os.path.join(dir_fig, folder, site, f"ace_{site}_{orientation}_{target_col}_{addition}_{period}_{comb}.png")
    else:
        filename = os.path.join(dir_fig, folder, site, f"ace_{site}_{orientation}_{target_col}_{addition}_{period}.png")
    fig.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"    Plot saved: {filename}")

def create_ace_predictor_plots(data, phi_predictors, predictors, site, orientation, target_col, addition, period, folder, comb, comb_add=False):
    """
    Create 2x2 subplot figure showing each predictor vs its transformation.
    
    Parameters
    ----------
    data : DataFrame
        Data with predictor variables
    phi_predictors : array
        Transformed predictor variables (n_predictors x n_samples)
    predictors : list
        Names of predictor variables
    site : str
        Site name
    orientation : str
        'AF' or 'MC'
    target_col : str
        Target variable name
    period : str
        Period name (e.g., 'all_years', 'growing_season')
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    # Color palette
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for idx, (pred_name, color) in enumerate(zip(predictors, colors)):
        ax = axes[idx]
        
        # Get original and transformed values
        x_orig = data[pred_name].values
        y_trans = phi_predictors[idx, :]
        
        # Scatter plot
        ax.scatter(x_orig, y_trans, alpha=0.6, s=40, color=color, edgecolors='black', linewidth=0.5)
        
        # Add smoothed line (LOWESS or polynomial)
        try:
            # Sort by original values for smooth plot
            sorted_idx = np.argsort(x_orig)
            x_sorted = x_orig[sorted_idx]
            y_sorted = y_trans[sorted_idx]
            
            # Fit polynomial
            z = np.polyfit(x_sorted, y_sorted, 2)  # quadratic fit
            p = np.poly1d(z)
            x_line = np.linspace(x_sorted.min(), x_sorted.max(), 100)
            ax.plot(x_line, p(x_line), "r-", linewidth=2, alpha=0.8, label='Fit (poly 2)')
        except:
            pass
        
        # Labels
        ax.set_xlabel(f'{pred_name} (Original)', fontsize=12, fontweight='bold')
        ax.set_ylabel(f'$\Phi_{{{pred_name}}}$ (Transformation)', fontsize=12, fontweight='bold')
        ax.set_title(f'{pred_name}', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10, loc='best')
    
    # Overall title
    fig.suptitle(f'{site} ({orientation}) - {target_col}: Predictor Transformations', 
                 fontsize=15, fontweight='bold', y=0.995)
    fig.tight_layout()
    
    # Save figure
    if comb_add==True:
        filename = os.path.join(dir_fig, folder, site, f"ace_predictors_{site}_{orientation}_{target_col}_{addition}_{period}_{comb}.png")
    else:
        filename = os.path.join(dir_fig, folder, site, f"ace_predictors_{site}_{orientation}_{target_col}_{addition}_{period}.png")
    fig.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"    Predictor plots saved: {filename}")

##### THE MOST UPDATED ACE IS IN THE CODE ACE_PANEL_PLOTS_BY_SITE_YEAR.py
#%% ACE analysis.
# 1st step: compare response of NEE and ET to drivers, for 30 min and gap filled data, for all years together
# and for separate years and separate growing seasons.
# 2nd step: 
#   a) if the behavior between measured and gap-filled data is similar, do ACE analysis for daily sums, for different growing seasons,
#      and plot the transformations for each predictor on top of each other, with points of different shape or color for the different growing season.
#   b) if the behavior between measured and gap-filled data is different, do ACE analysis for measured data only at 30-min scale, for different growing seasons,
#      and think better how to plot the data.
# 3rd step: plot regression between F_ACE and original data, and between the optimal theta and the sum of optimal transformations.
# Main ACE analysis loop over sites
print("\n" + "=" * 80)
print("ACE (Alternating Conditional Expectation) Analysis - Daily Scale")
print("=" * 80)
print(f"Predictors: {ace_predictors}")
print(f"Targets: {ace_targets}")
print(f"Smoothing kernel half-width (wl): {wl}")
print(f"Max outer iterations: {oi}, Max inner iterations: {ii}")
print("=" * 80 + "\n")

for site in ['Dornburg','Forst','Wendhausen']:
    print(f"\nProcessing {site}...")
    
    df_af = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_AF.csv"))
    df_mc = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_MC.csv"))
    
    # Load soil moisture data
    # try:
    #     df_spei = pd.read_csv(os.path.join(dir_spei, f"{site}_meteo_drought_indices_19500101_20251029.csv"), 
    #                          index_col="date", parse_dates=True)
    #     df_spei.index = pd.to_datetime(df_spei.index, format='%d/%m/%Y', dayfirst=True)
    #     df_spei = df_spei[["SM_0_25cm_runmean14"]]
    #     df_spei.rename(columns={"SM_0_25cm_runmean14": "SM"}, inplace=True)
    # except FileNotFoundError:
    #     print(f"  Warning: Soil moisture file not found for {site}, skipping ACE analysis")
    #     continue
    
    # Filter data to have only measured data
    
    for mode in ["measured_30min"]:
    # , "gapfilled_30min", "daily"]:
        if mode == "measured_30min":
            df_af_copy = df_af[(df_af['NEE_U50_f.QC_gp'] == 0) & (df_af['LE_U50_f.QC_gp'] == 0)]
            df_mc_copy = df_mc[(df_mc['NEE_U50_f.QC_gp'] == 0) & (df_mc['LE_U50_f.QC_gp'] == 0)]
        elif mode == "gapfilled_30min":
            df_af_copy = df_af
            df_mc_copy = df_mc
        elif mode == "daily":
            df_af_copy = df_af.resample('D').agg({
                'NEE_U50': 'sum', 'ET_U50': 'sum',
                'Rg': 'sum', 'Tair': 'mean', 'VPD': 'mean',
                'WS': 'mean'
            })
            df_af_copy = pd.concat([df_af_copy, df_spei], axis=1)
            df_mc_copy = df_mc.resample('D').agg({
                'NEE_U50': 'sum', 'ET_U50': 'sum',
                'Rg': 'sum', 'Tair': 'mean', 'VPD': 'mean',
                'WS': 'mean'
            })
            df_mc_copy = pd.concat([df_mc_copy, df_spei], axis=1)

        addition = mode
        for period in ["all_years", "growing_season", "non_growing_season", "full_year"]:
            
            folder=period
            if period == "all_years":
                period_add = f"{period}"
                
                for target in ace_targets:
                    for orientation, df_copy in [('AF', df_af_copy), ('MC', df_mc_copy)]:
                        result = run_ace_analysis(df_copy, site, orientation, target, ace_predictors, mode)
                        if result:
                            result_dict, phi_target, sum_phi_predictors, data, phi_predictors, f_ace = result
                            ace_results.append(result_dict)
                            print(f"    {target}: r={result_dict['maximal_correlation']:.4f}, R²={result_dict['r_squared']:.4f}, n={result_dict['n_samples']}")
                            # create_ace_plot(phi_target, sum_phi_predictors, f_ace, site, orientation, target, 
                                        # result_dict['maximal_correlation'], result_dict['r_squared'], addition, period_add, folder, "Rg_Ta_VPD_WS", False)
                            create_ace_predictor_plots(data, phi_predictors, ace_predictors, site, orientation, target, addition, period_add, folder, "Rg_Ta_VPD_WS", False)

            elif period == "growing_season":
                # filter here for the growing seasons according to when crops were sown and harvested
                for crop_idx, (crop_start, crop_end, year) in enumerate(zip(dict_crops[site]['start'], dict_crops[site]['end'], dict_crops[site]['years'])):
                    # mask_af = pd.Series(False, index=df_af_copy.index)
                    # mask_mc = pd.Series(False, index=df_mc_copy.index)
                    # mask_af |= (df_af_copy.index >= crop_start) & (df_af_copy.index <= crop_end)
                    # print(f'{year}',mask_af[mask_af==True])
                    df_af_copy_temp = df_af_copy.copy()[crop_start:crop_end]
                    # print(df_af_copy_temp)
                    # mask_mc |= (df_mc_copy.index >= crop_start) & (df_mc_copy.index <= crop_end)
                    df_mc_copy_temp = df_mc_copy.copy()[crop_start:crop_end]
                    period_add = f"{period}_{year}"
                    
                    for target in ace_targets:
                        for orientation, df_copy in [('AF', df_af_copy_temp), ('MC', df_mc_copy_temp)]:
                            result = run_ace_analysis(df_copy, site, orientation, target, ace_predictors, mode)
                            if result:
                                result_dict, phi_target, sum_phi_predictors, data, phi_predictors, f_ace = result
                                ace_results.append(result_dict)
                                print(f"    {target}: r={result_dict['maximal_correlation']:.4f}, R²={result_dict['r_squared']:.4f}, n={result_dict['n_samples']}")
                                # create_ace_plot(phi_target, sum_phi_predictors, f_ace, site, orientation, target, 
                                            # result_dict['maximal_correlation'], result_dict['r_squared'], addition, period_add, folder, "Rg_Ta_VPD_WS", False)
                                create_ace_predictor_plots(data, phi_predictors, ace_predictors, site, orientation, target, addition, period_add, folder, "Rg_Ta_VPD_WS", False)

            elif period == "non_growing_season":
                # filter here for the non-growing seasons. This goes from crop harvest until sowing of next crop
                # If that happens in spring next year, it is still assigned to the current year.
                for crop_idx, (crop_start, crop_end, year) in enumerate(zip(dict_crops[site]['start'][:5], dict_crops[site]['end'][:5], dict_crops[site]['years'][:5])):
                    crop_start_next_year = dict_crops[site]['start'][crop_idx+1]
                    df_af_copy_temp = df_af_copy.copy()[(df_af_copy.index > crop_end) & (df_af_copy.index < crop_start_next_year)]
                    df_mc_copy_temp = df_mc_copy.copy()[(df_mc_copy.index > crop_end) & (df_mc_copy.index < crop_start_next_year)]
                    # print(df_af_copy_temp)
                    period_add = f"{period}_{year}"
                    
                    for target in ace_targets:
                        for orientation, df_copy in [('AF', df_af_copy_temp), ('MC', df_mc_copy_temp)]:
                            result = run_ace_analysis(df_copy, site, orientation, target, ace_predictors, mode)
                            if result:
                                result_dict, phi_target, sum_phi_predictors, data, phi_predictors, f_ace = result
                                ace_results.append(result_dict)
                                print(f"    {target}: r={result_dict['maximal_correlation']:.4f}, R²={result_dict['r_squared']:.4f}, n={result_dict['n_samples']}")
                                # create_ace_plot(phi_target, sum_phi_predictors, f_ace, site, orientation, target, 
                                            # result_dict['maximal_correlation'], result_dict['r_squared'], addition, period_add, folder, "Rg_Ta_VPD_WS", False)
                                create_ace_predictor_plots(data, phi_predictors, ace_predictors, site, orientation, target, addition, period_add, folder, "Rg_Ta_VPD_WS", False)
            else:
                for year in range(2019, 2025):                    
                    start = pd.Timestamp(f"{year-1}-10-01")
                    end = pd.Timestamp(f"{year}-09-30 23:30")
                    df_af_copy_temp = df_af_copy.copy()[start:end]
                    df_mc_copy_temp = df_mc_copy.copy()[start:end]
                    period_add = f"{period}_{year}"
            
                    for target in ace_targets:
                        for orientation, df_copy in [('AF', df_af_copy_temp), ('MC', df_mc_copy_temp)]:
                            result = run_ace_analysis(df_copy, site, orientation, target, ace_predictors, mode)
                            if result:
                                result_dict, phi_target, sum_phi_predictors, data, phi_predictors, f_ace = result
                                ace_results.append(result_dict)
                                print(f"    {target}: r={result_dict['maximal_correlation']:.4f}, R²={result_dict['r_squared']:.4f}, n={result_dict['n_samples']}")
                                # create_ace_plot(phi_target, sum_phi_predictors, f_ace, site, orientation, target, 
                                            # result_dict['maximal_correlation'], result_dict['r_squared'], addition, period_add, folder, "Rg_Ta_VPD_WS", False)
                                create_ace_predictor_plots(data, phi_predictors, ace_predictors, site, orientation, target, addition, period_add, folder, "Rg_Ta_VPD_WS", False)

#%% For Mariensee
site='Mariensee'
df_af = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_AF.csv"))
df_mc = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_MC.csv"))

for mode in ["measured_30min"]:
    if mode == "measured_30min":
        df_af_copy = df_af[(df_af['NEE_U50_f.QC_gp'] == 0) & (df_af['LE_U50_f.QC_gp'] == 0)]
        df_mc_copy = df_mc[(df_mc['NEE_U50_f.QC_gp'] == 0) & (df_mc['LE_U50_f.QC_gp'] == 0)]
    elif mode == "gapfilled_30min":
        df_af_copy = df_af
        df_mc_copy = df_mc
    elif mode == "daily":
        df_af_copy = df_af.resample('D').agg({
            'NEE_U50': 'sum', 'ET_U50': 'sum',
            'Rg': 'sum', 'Tair': 'mean', 'VPD': 'mean',
            'WS': 'mean'
        })
        df_af_copy = pd.concat([df_af_copy, df_spei], axis=1)
        df_mc_copy = df_mc.resample('D').agg({
            'NEE_U50': 'sum', 'ET_U50': 'sum',
            'Rg': 'sum', 'Tair': 'mean', 'VPD': 'mean',
            'WS': 'mean'
        })
        df_mc_copy = pd.concat([df_mc_copy, df_spei], axis=1)

    addition = mode
    for period in ["all_years", "full_year"]:
        
        folder=period
        if period == "all_years":
            period_add = f"{period}"
            
            for target in ace_targets:
                for orientation, df_copy in [('AF', df_af_copy), ('MC', df_mc_copy)]:
                    result = run_ace_analysis(df_copy, site, orientation, target, ace_predictors, mode)
                    if result:
                        result_dict, phi_target, sum_phi_predictors, data, phi_predictors, f_ace = result
                        ace_results.append(result_dict)
                        print(f"    {target}: r={result_dict['maximal_correlation']:.4f}, R²={result_dict['r_squared']:.4f}, n={result_dict['n_samples']}")
                        # create_ace_plot(phi_target, sum_phi_predictors, f_ace, site, orientation, target, 
                                    # result_dict['maximal_correlation'], result_dict['r_squared'], addition, period_add, folder, "Rg_Ta_VPD_WS", False)
                        create_ace_predictor_plots(data, phi_predictors, ace_predictors, site, orientation, target, addition, period_add, folder, "Rg_Ta_VPD_WS", False)

        else:
            # For Mariensee include from 2018 to have the data that started in May included
            for year in range(2019, 2025):
                start = pd.Timestamp(f"{year-1}-10-01")
                end = pd.Timestamp(f"{year}-09-30 23:30")
                df_af_copy_temp = df_af_copy.copy()[start:end]
                df_mc_copy_temp = df_mc_copy.copy()[start:end]
                period_add = f"{period}_{year}"
        
                for target in ace_targets:
                    for orientation, df_copy in [('AF', df_af_copy_temp), ('MC', df_mc_copy_temp)]:
                        result = run_ace_analysis(df_copy, site, orientation, target, ace_predictors, mode)
                        if result:
                            result_dict, phi_target, sum_phi_predictors, data, phi_predictors, f_ace = result
                            ace_results.append(result_dict)
                            print(f"    {target}: r={result_dict['maximal_correlation']:.4f}, R²={result_dict['r_squared']:.4f}, n={result_dict['n_samples']}")
                            # create_ace_plot(phi_target, sum_phi_predictors, f_ace, site, orientation, target, 
                                        # result_dict['maximal_correlation'], result_dict['r_squared'], addition, period_add, folder, "Rg_Ta_VPD_WS", False)
                            create_ace_predictor_plots(data, phi_predictors, ace_predictors, site, orientation, target, addition, period_add, folder, "Rg_Ta_VPD_WS", False)

#%% Try different combinations of predictors to check how much variance we can explain
# for both ET and NEE.
ace_predictors = [["Rg", "Tair", "VPD", "WS"],["Rg", "Tair", "VPD"],
                  ["Rg", "Tair", "VPD", "Ustar"],["Rg", "Tair", "VPD", "Rn"],
                  ["Rn", "Tair", "VPD"], ["PAR", "Tair", "VPD"],
                  ["Rg", "Tair", "VPD", "Rn", "Ustar"],
                  ["Rg", "Tair", "VPD", "Rn", "Ustar", "WS"]]
comb = [["Rg_Ta_VPD_WS"],["Rg_Ta_VPD"],["Rg_Ta_VPD_UST"],["Rg_Ta_VPD_Rn"],
        ["Rg_Ta_VPD"],["PAR_Ta_VPD"],["Rg_Ta_VPD_Rn_UST"],"Rg_Ta_VPD_Rn_UST_WS"]
site='Dornburg'

df_af = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_AF.csv"))
df_mc = import_data_gapfilled_reduced(os.path.join(dir_flux, f"{site}_MC.csv"))
    
# Filter data to have only measured data
df_af_copy = df_af[(df_af['NEE_U50_f.QC_gp'] == 0) & (df_af['LE_U50_f.QC_gp'] == 0)]
df_mc_copy = df_mc[(df_mc['NEE_U50_f.QC_gp'] == 0) & (df_mc['LE_U50_f.QC_gp'] == 0)]

addition = mode
folder='different_predictors'
period_add = "all_years"
for comb,ace_pred in zip(comb,ace_predictors):     
    for target in ace_targets:
        for orientation, df_copy in [('AF', df_af_copy), ('MC', df_mc_copy)]:
            result = run_ace_analysis(df_copy, site, orientation, target, ace_pred, mode)
            if result:
                result_dict, phi_target, sum_phi_predictors, data, phi_predictors, f_ace = result
                # ace_results.append(result_dict)
                print(f"    {target}: r={result_dict['maximal_correlation']:.4f}, R²={result_dict['r_squared']:.4f}, n={result_dict['n_samples']}")
                create_ace_plot(phi_target, sum_phi_predictors, f_ace, site, orientation, target, 
                            result_dict['maximal_correlation'], result_dict['r_squared'], addition, period_add, folder, comb, True)
                create_ace_predictor_plots(data, phi_predictors, ace_pred, site, orientation, target, addition, period_add, folder, comb, True)
