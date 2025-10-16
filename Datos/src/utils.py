# Funtions for data preprocessing

#libraries
import pandas as pd
import numpy as np  
from scipy.integrate import cumulative_trapezoid
from sklearn.preprocessing import MinMaxScaler
#import torch
#from torch.utils.data import Dataset
from conection_utils import SSHDatabaseConnection
import os
import re




# Función para extraer los datos de la columna "data" del DataFrame y convertirlos en un array de numpy
def get_column_values(data):
    data_out = np.array([float(n) for n in data.split(",")])               
    return data_out

# Función para calcular la integral acumulativa de un array de numpy
def charge(current, time, type_time="S"):
    """
    Calcula la carga acumulada a partir de corriente y tiempo mediante integración numérica.

    Args:
        current (numpy.ndarray): Array de valores de corriente en amperios (A).
        time (numpy.ndarray): Array de valores de tiempo en segundos (s).
        type_time (str): Unidad del tiempo. "S" (segundos), "H" (horas), "M" (minutos). 
                         Por defecto es "S".

    Returns:
        numpy.ndarray: Array de carga acumulada en culombios (C).

    Ejemplo:
        >>> current = np.array([2.0, 3.0, 1.0, 4.0])
        >>> time = np.array([0, 1, 2, 3])
        >>> charge(current, time, type_time="H")
        array([  2.,   8.,  10.,  22.])
    """
    # Validar type_time
    conversion_factors = {"S": 3600, "M": 60, "H": 1}
    if type_time not in conversion_factors:
        raise ValueError("type_time debe ser 'S', 'M' o 'H'.")

    # Ajustar la escala del tiempo
    T = conversion_factors[type_time]

    # Convertir a numpy arrays para garantizar compatibilidad
    current = np.asarray(current)
    time = np.asarray(time)

    # Verificar longitud de las entradas
    if len(current) != len(time):
        raise ValueError("current y time deben tener la misma longitud.")

    # Asegurarse de tener un valor inicial en t=0
    if time[0] != 0:
        time = np.insert(time, 0, 0)
        current = np.insert(current, 0, current[0])

    # Calcular la carga usando la regla del trapecio
    Q_calculated = (1 / T) * cumulative_trapezoid(current, time)

    return abs(Q_calculated[-1])

# ===============================
# 2. Expandir columnas tipo lista
# ===============================

def parse_list_column(col):
    """Convierte texto de lista en np.array"""
    if isinstance(col, str):
        try:
            values = [float(x) for x in col.split(",")]
            return np.array(values)
        except:
            return np.array([])
    elif isinstance(col, list):
        return np.array(col)
    else:
        return np.array([])
    

# ===============================
# 3. Extraer características tempranas
# ===============================    
def compute_features(df_cycles, n_early=15):

    """
    df_cycles: dataframe with columns ['data_experiment','Cycle_Index','SOH','Voltage','Current']
    returns: DataFrame per experiment with early features
    """

    rows = []
    for exp, g in df_cycles.groupby('data_experiment'):
        g = g.sort_values('Cycle_Index').reset_index(drop=True)
        # parse arrays if needed (Voltage/Current may be series per row)
        # early subset
        early = g[g['Cycle_Index'] <= g['Cycle_Index'].min() + n_early - 1]
        if len(early) == 0:
            early = g.iloc[:min(n_early, len(g))]
        # early slope of SOH
        if len(early) >= 2:
            x = early['Cycle_Index'].values
            y = early['SOH'].values
            slope = np.polyfit(x, y, 1)[0]
            delta = y[-1] - y[0]
        else:
            slope = 0.0
            delta = 0.0
        # mean voltage drop or IR estimate in early cycles if Voltage/Current arrays exist
        avg_ir = np.nan
        try:
            irs = []
            for _, r in early.iterrows():
                V = parse_list_column(r.get('Voltage', []))
                I = parse_list_column(r.get('Current', []))
                if len(V)>1 and len(I)>1 and len(V)==len(I):
                    # approximate IR as median(ΔV/ΔI) for points where ΔI!=0
                    dV = np.diff(V)
                    dI = np.diff(I)
                    mask = (np.abs(dI) > 1e-6)
                    if mask.any():
                        irs.append(np.median(dV[mask]/dI[mask]))
            avg_ir = np.nanmean(irs) if len(irs)>0 else np.nan
        except Exception:
            avg_ir = np.nan
        rows.append({
            'data_experiment': exp,
            'early_slope_soh': float(slope),
            'early_delta_soh': float(delta),
            'early_avg_ir': float(avg_ir) if not np.isnan(avg_ir) else 0.0,
            'n_cycles_observed': int(g['Cycle_Index'].max())
            })
    return pd.DataFrame(rows)

# =========================================
# 3. Reemplazar NaN con media de ventana
# =========================================

def replace_nan_with_window_mean(df, columns, window_size=15):
    """
    Reemplaza NaN con la media de una ventana fija de 15 puntos alrededor del valor faltante
    """
    df_clean = df.copy()
    
    for column in columns:
        # Crear una copia de la columna
        clean_series = df[column].copy()
        
        # Encontrar índices de valores NaN
        nan_indices = clean_series[clean_series.isna()].index
        
        for idx in nan_indices:
            # Calcular ventana alrededor del NaN
            start_idx = max(0, idx - window_size // 2)
            end_idx = min(len(df), idx + window_size // 2 + 1)
            
            # Obtener datos de la ventana (excluyendo el NaN actual)
            window_data = clean_series.iloc[start_idx:end_idx]
            valid_data = window_data.dropna()
            
            # Si hay datos válidos en la ventana, calcular media
            if len(valid_data) > 0:
                clean_series.loc[idx] = valid_data.mean()
            else:
                # Si no hay datos válidos, usar media global
                clean_series.loc[idx] = df[column].mean()
        
        df_clean[column] = clean_series
    
    return df_clean

# =========================================
# 4. Reemplazar outliers con mediana rolling
# =========================================

def robust_rolling_outliers(df, columns, window_size=50):
    """
    Versión robusta que maneja ventanas incompletas
    """
    df_clean = df.copy()
    
    for column in columns:
        # Calcular con min_periods=3 para requerir mínimo 3 puntos
        rolling_Q1 = df[column].rolling(
            window=window_size, 
            center=True, 
            min_periods=3  # ¡IMPORTANTE! Mínimo de puntos válidos
        ).quantile(0.25)
        
        rolling_Q3 = df[column].rolling(
            window=window_size, 
            center=True, 
            min_periods=3
        ).quantile(0.75)
        
        rolling_IQR = rolling_Q3 - rolling_Q1
        
        # Calcular mediana rolling con mismo min_periods
        rolling_median = df[column].rolling(
            window=window_size, 
            center=True, 
            min_periods=3
        ).median()
        
        # Definir límites solo donde hay suficientes datos
        lower_bound = rolling_Q1 - 1.5 * rolling_IQR
        upper_bound = rolling_Q3 + 1.5 * rolling_IQR
        
        # Máscara de outliers (solo donde tenemos límites válidos)
        outliers_mask = ((df[column] < lower_bound) | (df[column] > upper_bound)) & ~lower_bound.isna()
        
        # Reemplazar outliers
        df_clean[column] = np.where(outliers_mask, rolling_median, df[column])
    
    return df_clean

# ===============================
def optimized_data_cleaning_pipeline(main_table, detail_table):
    """
    Pipeline completo optimizado para tu caso
    """
    #Crear tunnel
    connector = SSHDatabaseConnection(False)
    connector.create_tunnel()
    connector.connect_to_database()

    cursor = connector.db_connection.cursor()

    # Consulta la tabla de experiemntos usando pandas para obtener un DataFrame llamado df_battery_steps
    query = f"""
    SELECT id, C_rate, DOD FROM  {main_table} where Temperatura = 30"""
    # Conectar a SQL
    
    print("=== INICIANDO LIMPIEZA OPTIMIZADA ===")
    print("1. Cargando datos principales...")
    main_df = pd.read_sql(query, connector.db_connection)
    
    print("2. Cargando y limpiando datos detalle por lotes...")
    all_cleaned_details = []
    batch_size = 10  # Procesar 15 experimentos a la vez
    
    for i in range(0, len(main_df), batch_size):
        batch_ids = main_df.iloc[i:i+batch_size]['id'].tolist()
        placeholders = ','.join(['%s'] * len(batch_ids))
        
        detail_query = f"""
        SELECT data_experiment, Cycle_Index, soh FROM {detail_table} 
        WHERE data_experiment IN ({placeholders})
        ORDER BY data_experiment
        """
        
        detail_df = pd.read_sql(detail_query, connector.db_connection, params=batch_ids)
        
        # Usar limpieza ultra-rápida
        detail_df.dropna(inplace=True)

        # Reemplazar outliers
        detail_df = robust_rolling_outliers(detail_df, ['soh'])
        all_cleaned_details.append(detail_df)
        
        print(f"   Lote {i//batch_size + 1}/{(len(main_df)-1)//batch_size + 1} procesado")
    
    # Combinar resultados
    final_details_df = pd.concat(all_cleaned_details, ignore_index=True)
    
    print("3. Limpieza completada:")
    print(f"   - Datos principales: {len(main_df)} filas")
    print(f"   - Datos detalle: {len(final_details_df)} filas")
    print(f"   - Memoria usada: {final_details_df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    return main_df, final_details_df

# USO FINAL
# main_df, details_df = optimized_data_cleaning_pipeline(
#     "tu_connection_string", 
#     "tabla_experimentos", 
#     "tabla_detalles"
# )


# ===============================
# Reducción de dimensionalidad
# ===============================

import numpy as np

def paa_numpy(series: np.ndarray, n_segments: int) -> np.ndarray:
    """
    series: 1D numpy array length N
    n_segments: número deseado de segmentos M
    devuelve: array de length M con la media en cada segmento (PAA)
    """
    N = series.shape[0]
    if N == 0:
        return np.zeros(n_segments)
    if n_segments >= N:
        # no reducimos (o podríamos interpolar) — devolvemos copia o pad
        out = np.full(n_segments, np.nan)
        out[:N] = series
        return out

    # asignación de bins (0..M-1)
    bins = (np.floor(np.arange(N) * n_segments / N)).astype(int)
    # asegurarnos que el último índice caiga en M-1
    bins[-1] = n_segments - 1

    sums = np.bincount(bins, weights=series, minlength=n_segments)
    counts = np.bincount(bins, minlength=n_segments)

    # evitar división por 0 (si hay bins vacíos): los rellenamos por interpolación simple
    with np.errstate(invalid='ignore', divide='ignore'):
        means = sums / counts
    # localizar bins vacíos y rellenar con interpolación lineal en índices válidos
    empty = counts == 0
    if empty.any():
        idx = np.arange(n_segments)
        valid = ~empty
        if valid.sum() == 0:
            return np.zeros(n_segments)
        means[empty] = np.interp(idx[empty], idx[valid], means[valid])
    return means

def extraer_numero_ciclos(nombre):
    match = re.search(r'(\d+)(?=Ciclos)', nombre)
    return int(match.group(1)) if match else float('inf')


# ===============================
# Extraer datos faltantes
# ===============================

def extract_missing_data(ruta:str, name_sheet:str, use_abs_current: bool = True):
    # Ruta de la carpeta donde están los archivos
    ruta_carpeta= f"{ruta}"

    # Obtener todos los archivos Excel de la carpeta
    archivos = [f for f in os.listdir(ruta_carpeta) if f.endswith('.xlsx') or f.endswith('.xls')]

    # Ordenar los archivos (por nombre o número)
    archivos_ordenados = sorted(archivos, key=extraer_numero_ciclos)  # puedes usar sort(key=...) si quieres un criterio específico
    print(f"Archivos encontrados: {archivos_ordenados}")
    # Crear una lista para guardar los DataFrames
    lista_df = []
    capacidades_list = []

    # --- contador acumulativo de ciclos ---
    offset_ciclo = 0  # valor inicial

    # Leer cada archivo y añadirlo a la lista
    for archivo in archivos_ordenados:
        ruta_archivo = os.path.join(ruta_carpeta, archivo)
        df_ini = pd.read_excel(ruta_archivo, sheet_name=name_sheet, usecols="A,D,E,F,G,H")

        mask = df_ini.iloc[:,3] == 5
        df = df_ini[mask]

         # obtener todos los ciclos únicos de este archivo
        ciclos_locales = sorted(df.iloc[:, 2].unique())
        print(f"Procesando {archivo}")
        # crear un mapeo entre ciclo local → ciclo global
        
        
        for ciclo_local, group in df.groupby(df.iloc[:, 2], sort=True):
            if archivo == archivos_ordenados[0]:
                ciclo_global = ciclo_local
            else:
                ciclo_global = ciclo_local + offset_ciclo*ciclos_locales[-1]

            group = group.sort_values(by=group.columns[0])  # ordenar por tiempo (columna 0)

            volt = group.iloc[:,5].to_numpy()
            curr = group.iloc[:,4].to_numpy()
            time = group.iloc[:,1].to_numpy()

            volt_paa = volt#paa_numpy(volt, len(volt)//20)
            curr_paa = curr#paa_numpy(curr, len(volt)//20)
            time_paa = time#paa_numpy(time, len(volt)//20)
            carga = charge(curr_paa, time_paa, type_time="S")
            
            

            tmp = pd.DataFrame({
                'Cycle_Index': ciclo_global,
                'Time': time_paa,
                'volt': volt_paa,
                'curr': curr_paa,
                
            })
            lista_df.append(tmp)

            capacidades_list.append({
                'Cycle_Index': ciclo_global,
                'Carga': carga
            })
        print(f'Ciclo: {ciclo_global}')
        offset_ciclo += 1

    # Unir todos los DataFrames uno debajo del otro
    df_final = pd.concat(lista_df, ignore_index=True)
    capacidades = pd.DataFrame(capacidades_list, columns=['Cycle_Index', 'Carga'])
    datafilename = os.path.basename(ruta)
    capacidades.to_csv(f'capacidades_{datafilename}.csv', index=False)

    return {"details":df_final, "batteries_info":capacidades}

def datos_final(ruta:str, dod:int, c_rate:float, temp:int, id):
    # Extraer datos
    df = pd.read_csv(ruta)
    # Agregar columnas fijas
    df.insert(0, 'id', id)
     # Calcular SOH asumiendo capacidad nominal de 4.5 Ah
    df['SOH'] = df['Carga']/4.5
    df['C_rate'] = c_rate
    df['Temperatura'] = temp
    df['DOD'] = dod
    datafilename = os.path.basename(ruta)
    df.to_csv(f'capacidades_{datafilename}.csv', index=False)
    return df
    
    
    

