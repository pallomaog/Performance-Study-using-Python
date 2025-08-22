import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.impute import SimpleImputer
import warnings

warnings.filterwarnings('ignore')

if not os.path.exists("charts"):
    os.makedirs("charts")

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.2)
strong_blues_palette = sns.color_palette("Blues_d", n_colors=7)

try:
    df = pd.read_excel("test_dataset.xlsx", engine='openpyxl')
except FileNotFoundError:
    print("Erro: O arquivo 'test_dataset.xlsx' não foi encontrado.")
    exit()

numerical_cols = ['Hours Studied', 'Attendance', 'Tutoring Sessions', 'Physical Activity', 'Sleep Hours', 'Previous Scores', 'Exam Score']
categorical_cols = ['Parental Involvement', 'Motivation Level', 'Family Income', 'Teacher Quality', 'Access to Resources', 'Extracurricular Activities', 'Internet Access', 'School Type', 'Peer Influence', 'Learning Disabilities', 'Parental Education Level', 'Distance from Home', 'Gender', 'Performance']
target_col = 'Exam Score'

education_mapping = {
    'Ensino Fundamental': 0, 'Ensino Médio': 1, 'Ensino Superior': 2,
    'Pós-graduação': 3, 'High School': 1, 'College': 2, 'Postgraduate': 3
}
if 'Parental Education Level' in df.columns:
    df['Parental Education Level_Encoded'] = df['Parental Education Level'].map(education_mapping)
    numerical_cols.append('Parental Education Level_Encoded')
else:
     print("Aviso: Coluna 'Parental Education Level' não encontrada para codificação.")

teacher_quality_mapping = {
    'Low': 0, 'Medium': 1, 'High': 2
}
if 'Teacher Quality' in df.columns:
    df['Teacher Quality_Encoded'] = df['Teacher Quality'].map(teacher_quality_mapping)
    numerical_cols.append('Teacher Quality_Encoded')
else:
     print("Aviso: Coluna 'Teacher Quality' não encontrada para codificação.")

numerical_cols_existing = [col for col in numerical_cols if col in df.columns]
categorical_cols_existing = [col for col in categorical_cols if col in df.columns]

for col in numerical_cols_existing:
    if df[col].isnull().sum() > 0 and not df[col].dropna().empty:
        df[col] = df[col].fillna(df[col].mean())
    elif df[col].isnull().sum() > 0 and df[col].dropna().empty:
         print(f"Aviso: Coluna '{col}' é toda NaN após dropna. Imputação por média não aplicada.")

for col in categorical_cols_existing:
    if df[col].isnull().sum() > 0 and not df[col].dropna().empty:
        mode_val = df[col].mode()
        if not mode_val.empty:
            df[col] = df[col].fillna(mode_val[0])
        else:

             print(f"Aviso: Coluna '{col}' é toda NaN ou não tem moda válida após dropna. Imputação por moda não aplicada.")

variables_to_analyze = [
    'Hours Studied', 'Attendance', 'Parental Involvement', 'Access to Resources',
    'Extracurricular Activities', 'Sleep Hours', 'Previous Scores', 'Motivation Level',
    'Internet Access', 'Tutoring Sessions', 'Family Income', 'Teacher Quality',
    'School Type', 'Peer Influence', 'Physical Activity', 'Learning Disabilities',
    'Parental Education Level',
    'Distance from Home', 'Gender', 'Performance'
]

ordinal_category_orders = {
    'Parental Involvement': ['Low', 'Medium', 'High'],
    'Motivation Level': ['Low', 'Medium', 'High'],
    'Family Income': ['Low', 'Medium', 'High'],
    'Teacher Quality': ['High', 'Medium', 'Low'],
    'Parental Education Level': ['Ensino Fundamental', 'Ensino Médio', 'Ensino Superior', 'Pós-graduação', 'High School', 'College', 'Postgraduate'],
    'Distance from Home': ['Far', 'Moderate', 'Near'],
    'Performance': ['Low', 'Intermediate', 'High']
}

print(f"--- Análise das Relações com '{target_col}' ---")

for variable in variables_to_analyze:
    if variable not in df.columns or variable == target_col:
        if variable != target_col:
             print(f"Aviso: Variável '{variable}' não encontrada no DataFrame. Pulando análise de relação.")
        continue

    print(f"\n--- Relação: {variable} vs {target_col} ---")

    if variable in categorical_cols_existing:
        x_col_data = df[variable]
        y_col_data = df[target_col]
        plot_df = pd.DataFrame({variable: x_col_data, target_col: y_col_data}).dropna()

        if not plot_df.empty and plot_df[target_col].nunique() > 0:
            plt.figure(figsize=(10, 6))
            category_order = None
            if variable in ordinal_category_orders:
                specified_order = ordinal_category_orders[variable]
                category_order = [cat for cat in specified_order if cat in plot_df[variable].unique()]
            if (not category_order or not category_order) and variable in plot_df.columns and not plot_df[variable].dropna().empty:
                 mean_order = plot_df.groupby(variable)[target_col].mean().sort_values(ascending=False).index
                 category_order = mean_order.tolist()
            elif not category_order:
                 category_order = plot_df[variable].unique().tolist()

            if category_order and not plot_df[target_col].dropna().empty:
                sns.barplot(data=plot_df, x=variable, y=target_col, ci=95, palette=strong_blues_palette, order=category_order)

                plt.title(f'Média de {target_col} por {variable}')
                plt.xlabel(variable)
                plt.ylabel(f'Média de {target_col}')

                if plot_df[variable].nunique() > 5 or (category_order and len(category_order) > 5):
                    plt.xticks(rotation=45, ha='right')
                else:
                    plt.xticks(rotation=0)

                valid_plot_data = plot_df[[variable, target_col]].dropna()
                if not valid_plot_data.empty:
                     mean_scores_by_category_for_ylim = valid_plot_data.groupby(variable)[target_col].mean().reindex(category_order).dropna()
                else:
                     mean_scores_by_category_for_ylim = pd.Series(dtype=float)

                if not mean_scores_by_category_for_ylim.empty:
                    min_mean = mean_scores_by_category_for_ylim.min()
                    max_mean = mean_scores_by_category_for_ylim.max()
                    mean_range = max_mean - min_mean
                    buffer_proportion = 0.15
                    buffer_value = mean_range * buffer_proportion
                    y_lower_limit = max(0, min_mean - buffer_value) if not pd.isna(min_mean) else 0
                    y_upper_limit = max_mean + buffer_value if not pd.isna(max_mean) else None

                    if y_upper_limit is not None and (y_lower_limit is None or y_upper_limit > y_lower_limit):
                         plt.ylim(y_lower_limit, y_upper_limit)
                    elif not pd.isna(max_mean) and max_mean > 0:
                         plt.ylim(0, max_mean * 1.1)
                    elif not pd.isna(max_mean) and max_mean == 0:
                         plt.ylim(-1, 1)

                plt.tight_layout()
                plot_filename = os.path.join("charts", f"corr_barplot_mean_{variable.replace(' ', '_')}_vs_{target_col.replace(' ', '_')}.png")
                plt.savefig(plot_filename)
                plt.close()

                if not valid_plot_data.empty:
                     mean_scores_by_category = valid_plot_data.groupby(variable)[target_col].mean().reindex(category_order).dropna()
                else:
                     mean_scores_by_category = pd.Series(dtype=float)


                if not mean_scores_by_category.empty:
                     print("\nMédias de Exam Score por categoria:")
                     print(mean_scores_by_category.apply(lambda x: f'{x:.2f}'))

                     print("\nInterpretação, Insights e Recomendações:")
                     if len(mean_scores_by_category) > 1:
                         best_cat = mean_scores_by_category.idxmax()
                         worst_cat = mean_scores_by_category.idxmin()
                         diff = mean_scores_by_category.max() - mean_scores_by_category.min()
                         print(f"   - Maior média em '{best_cat}', menor em '{worst_cat}' (Diferença: {diff:.2f}).")
                         overall_mean = df[target_col].mean() if target_col in df.columns and not df[target_col].dropna().empty else 0
                         if abs(diff) > (overall_mean * 0.1):
                             print(f"   - Diferença notável entre categorias. '{variable}' impacta significativamente. Promova características das categorias de alto desempenho.")
                         else:
                             print(f"   - Médias entre categorias são próximas. Impacto não acentuado. Foco em variáveis com efeitos mais claros.")
                     elif len(mean_scores_by_category) == 1:
                         print(f"   - Apenas uma categoria válida para análise ('{mean_scores_by_category.index[0]}'). Não é possível avaliar a influência das diferenças de categoria.")
                     else:
                          print(f"   - Dados de '{variable}' inválidos ou insuficientes para calcular médias por categoria após limpeza.")

                else:
                     print(f"Dados insuficientes ou inválidos para calcular médias por categoria para '{variable}'.")


            else:
                 print(f"Dados insuficientes ou inválidos para plotar a média de '{target_col}' por '{variable}'. Category_order vazio ou target_col sem dados válidos para agrupar.")


        else:
            print(f"Dados insuficientes ou inválidos para plotar a média de '{target_col}' por '{variable}'. Plot_df vazio ou target_col sem variação.")

    elif variable in numerical_cols_existing and variable not in [c.replace('_Encoded', '') for c in numerical_cols_existing if c.endswith('_Encoded')]:

          col_name = variable
          x_col_data = df[col_name]
          y_col_data = df[target_col]
          valid_index = x_col_data.dropna().index.intersection(y_col_data.dropna().index)
          x_col_data_clean = x_col_data.loc[valid_index]
          y_col_data_clean = y_col_data.loc[valid_index]

          if len(valid_index) > 1:
              plt.figure(figsize=(10, 6))
              sns.scatterplot(x=x_col_data_clean, y=y_col_data_clean, alpha=0.6, color=strong_blues_palette[1], s=50)
              if len(valid_index) > 1:
                  sns.regplot(x=x_col_data_clean, y=y_col_data_clean, scatter=False, color=strong_blues_palette[4], line_kws={'linewidth': 2.5})

              if len(valid_index) > 1 and x_col_data_clean.nunique() > 1:
                  correlation = x_col_data_clean.corr(y_col_data_clean)
                  plt.title(f'Relação entre {variable} e {target_col} (Correlação: {correlation:.2f})')
                  print(f"Correlação de Pearson: {correlation:.2f}")
                  print("Interpretação, Insights e Recomendações:")
                  if abs(correlation) >= 0.7:
                       print(f"   - Forte {'positiva' if correlation > 0 else 'negativa'} correlação. Essa variável é um forte preditor. Capitalize/mitigue seu impacto.")
                  elif abs(correlation) >= 0.3:
                       print(f"   - Moderada {'positiva' if correlation > 0 else 'negativa'} correlação. Tem influência notável. Explore como otimizar os aspectos relacionados.")
                  else:
                       print(f"   - Correlação fraca ou inexistente ({correlation:.2f}). Isoladamente, não é preditor significativo. Foque em outros fatores.")
              else:
                   plt.title(f'Relação entre {variable} e {target_col} (Correlação: N/A)')
                   print(f"Dados insuficientes ou sem variação no X para calcular correlação para '{variable}'.")


              plt.xlabel(variable)
              plt.ylabel(target_col)
              plt.tight_layout()
              plot_filename = os.path.join("charts", f"corr_scatter_{variable.replace(' ', '_')}_vs_{target_col.replace(' ', '_')}.png")
              plt.savefig(plot_filename)
              plt.close()

          else:
               print(f"Dados insuficientes para plotar ou calcular correlação para '{variable}'.")


print("\n--- Fim da Análise de Relações ---")

print("\n--- Início da Análise de Cluster ---")

cluster_features_list = [col for col in numerical_cols_existing if col != target_col and col != 'Performance']

cluster_features_df = df[cluster_features_list].copy()

if cluster_features_df.isnull().sum().sum() > 0 or np.isinf(cluster_features_df).sum().sum() > 0:
    cluster_features_df = cluster_features_df.replace([np.inf, -np.inf], np.nan)
    if not cluster_features_df.dropna().empty:
        imputer = SimpleImputer(strategy='mean')
        cluster_features_df = pd.DataFrame(imputer.fit_transform(cluster_features_df), columns=cluster_features_df.columns, index=cluster_features_df.index)
    else:
         print("Aviso: Todas as features de clusterização se tornaram NaN ou Inf após limpeza. Análise de cluster será pulada.")
         cluster_features_list = []

if not cluster_features_list or cluster_features_df.empty or cluster_features_df.shape[0] < 2:
    print("Análise de cluster pulada: Dados insuficientes, features inválidas ou todas NaN/Inf após limpeza.")
else:
    zero_variance_cols = cluster_features_df.columns[(cluster_features_df.var() == 0).fillna(True)]
    if len(zero_variance_cols) > 0:
        print(f"Aviso: Removendo colunas com variância zero antes de escalar para clustering: {list(zero_variance_cols)}")
        cluster_features_df_scaled_ready = cluster_features_df.drop(columns=zero_variance_cols)
    else:
        cluster_features_df_scaled_ready = cluster_features_df.copy()

    if cluster_features_df_scaled_ready.empty or cluster_features_df_scaled_ready.shape[1] == 0:
        print("Análise de cluster pulada: Nenhuma feature válida restante após remover colunas com variância zero.")
    elif cluster_features_df_scaled_ready.shape[0] < 2:
         print("Análise de cluster pulada: Menos de 2 amostras válidas após limpeza e remoção de features de variância zero.")
    else:
        scaler = StandardScaler()
        scaled_cluster_features = scaler.fit_transform(cluster_features_df_scaled_ready)

        inertia = []
        silhouette_scores = []
        k_range = range(2, min(11, scaled_cluster_features.shape[0]))

        if len(k_range) > 0:
             if scaled_cluster_features.shape[0] >= max(k_range) and scaled_cluster_features.shape[1] > 0:
                 for k in k_range:
                      if scaled_cluster_features.shape[0] >= k:
                          try:
                              kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                              kmeans.fit(scaled_cluster_features)
                              inertia.append(kmeans.inertia_)

                              if k >= 2 and scaled_cluster_features.shape[0] > k:
                                   silhouette_scores.append(silhouette_score(scaled_cluster_features, kmeans.labels_))
                              else:
                                   silhouette_scores.append(np.nan)
                          except Exception as e:
                              print(f"Erro ao rodar KMeans para K={k}: {e}")
                              inertia.append(np.nan)
                              silhouette_scores.append(np.nan)

                 valid_k_elbow = [k for k, val in zip(k_range, inertia) if not np.isnan(val)]
                 valid_inertia = [val for val in inertia if not np.isnan(val)]
                 if valid_k_elbow:
                     plt.figure(figsize=(10, 6))
                     plt.plot(valid_k_elbow, valid_inertia, marker='o', linestyle='--')
                     plt.title('Método do Cotovelo')
                     plt.xlabel('Número de Clusters (K)')
                     plt.ylabel('Inércia')
                     plt.xticks(valid_k_elbow)
                     plt.grid(True)
                     plt.tight_layout()
                     plt.savefig(os.path.join("charts", "kmeans_elbow_method.png"))
                     plt.close()
                 else:
                     print("Não foi possível gerar o gráfico do Método do Cotovelo (dados insuficientes ou erros nos cálculos).")


                 valid_silhouette_k = [k for k, score in zip(k_range, silhouette_scores) if not np.isnan(score)]
                 valid_silhouette_scores = [score for score in silhouette_scores if not np.isnan(score)]
                 if valid_silhouette_k:
                     plt.figure(figsize=(10, 6))
                     plt.plot(valid_silhouette_k, valid_silhouette_scores, marker='o', linestyle='--')
                     plt.title('Silhouette Score por K')
                     plt.xlabel('Número de Clusters (K)')
                     plt.ylabel('Silhouette Score Médio')
                     plt.xticks(valid_silhouette_k)
                     plt.grid(True)
                     plt.tight_layout()
                     plt.savefig(os.path.join("charts", "kmeans_silhouette_score.png"))
                     plt.close()
                 else:
                      print("Não foi possível gerar o gráfico do Silhouette Score (dados insuficientes, erros nos cálculos ou K < 2).")


                 chosen_k = 3
                 if scaled_cluster_features.shape[0] >= chosen_k and chosen_k >= 2:
                      try:
                          kmeans = KMeans(n_clusters=chosen_k, random_state=42, n_init=10)
                          cluster_labels = kmeans.fit_predict(scaled_cluster_features)
                          df['Cluster'] = pd.Series(cluster_labels, index=cluster_features_df_scaled_ready.index)


                          print(f"\nAnálise das características dos {chosen_k} clusters:")
                          cluster_analysis_cols = list(cluster_features_df_scaled_ready.columns) + [target_col]

                          cluster_analysis_cols_existing_in_df = [col for col in cluster_analysis_cols if col in df.columns]

                          if not df.empty and cluster_analysis_cols_existing_in_df and 'Cluster' in df.columns:
                              cluster_summary_numeric = df.dropna(subset=['Cluster']).groupby('Cluster')[cluster_analysis_cols_existing_in_df].mean()

                              print("\nMédias das features por Cluster:")
                              print(cluster_summary_numeric)

                              print("\nContagem por Cluster:")
                              print(df['Cluster'].value_counts().sort_index())

                              if chosen_k > 1 and not cluster_summary_numeric.empty:
                                  print("\nInterpretação e Recomendações por Cluster:")
                                  for i in sorted(df['Cluster'].dropna().unique()):
                                       print(f"\n--- Cluster {i} ---")
                                       if i in cluster_summary_numeric.index:
                                           exam_score_mean = cluster_summary_numeric.loc[i, target_col] if target_col in cluster_summary_numeric.columns else np.nan
                                           overall_mean = df[target_col].mean() if target_col in df.columns and not df[target_col].dropna().empty else 0

                                           if not pd.isna(exam_score_mean):
                                               performance_desc = 'ACIMA' if exam_score_mean > overall_mean else ('ABAIXO' if exam_score_mean < overall_mean else 'próximo à')
                                               print(f"   - Exam Score Médio: {exam_score_mean:.2f}. Este cluster tem performance {performance_desc} média geral ({overall_mean:.2f}).")
                                               if exam_score_mean > overall_mean:
                                                    print("   - Recomendação: Identificar melhores práticas e características deste grupo de alto desempenho. Usar como exemplo para estratégias de ensino ou estudo.")
                                               elif exam_score_mean < overall_mean:
                                                    print("   - Recomendação: Focar intervenção e suporte direcionados neste grupo de baixo desempenho. Adaptar métodos de ensino ou oferecer recursos adicionais.")
                                               else:
                                                    print("   - Recomendação: Monitorar o progresso deste grupo. Aplicar estratégias gerais de reforço que se mostrem eficazes.")
                                           else:
                                                print(f"   - Exam Score Médio: N/A. Dados insuficientes para calcular o score médio para este cluster ou a coluna '{target_col}' não está disponível no resumo.")

                                       else:
                                            print(f"   - Resumo das médias não disponível para Cluster {i}. Pode estar vazio ou não ter dados válidos para as features analisadas.")


                                  if scaled_cluster_features.shape[1] >= 2:
                                       n_components = min(2, scaled_cluster_features.shape[1])
                                       if n_components >= 2:
                                            pca = PCA(n_components=n_components)
                                            principal_components = pca.fit_transform(scaled_cluster_features)
                                            pca_df = pd.DataFrame(data = principal_components, columns = [f'principal component {i+1}' for i in range(n_components)], index=cluster_features_df_scaled_ready.index)
                                            pca_df['Cluster'] = df.loc[pca_df.index, 'Cluster']


                                            plt.figure(figsize=(10, 8))
                                            sns.scatterplot(x='principal component 1', y='principal component 2', hue='Cluster', data=pca_df, palette='viridis', s=100, alpha=0.7)
                                            plt.title(f'Visualização dos Clusters ({chosen_k} Clusters) via PCA')
                                            explained_variance = pca.explained_variance_ratio_[:n_components]
                                            plt.xlabel(f'PC 1 ({explained_variance[0]*100:.1f}%)')
                                            if n_components > 1:
                                                plt.ylabel(f'PC 2 ({explained_variance[1]*100:.1f}%)')
                                            plt.grid(True)
                                            plt.tight_layout()
                                            plot_filename = os.path.join("charts", "kmeans_pca_visualization.png")
                                            plt.savefig(plot_filename)
                                            plt.close()
                                       else:
                                            print("Não foi possível realizar PCA 2D: Menos de 2 componentes principais disponíveis.")
                                  else:
                                        print("Não foi possível realizar PCA: Menos de 2 features disponíveis após escalonamento e remoção de variância zero.")
                          else:
                                print("Dados insuficientes ou colunas de análise de cluster inválidas no DataFrame original para gerar o resumo do cluster.")


                      except Exception as e:
                          print(f"Erro durante o K-Means final ou análise/visualização de clusters: {e}")
                 else:
                      print(f"Dados insuficientes ({scaled_cluster_features.shape[0]} amostras válidas) para aplicar KMeans com K={chosen_k}. Escolha um K menor.")
             else:
                  print(f"Dados insuficientes para calcular inércia ou silhouette score para o range de K (mínimo {min(k_range)} amostras e > 0 features necessários).")
        else:
             print("Intervalo de K para análise de cluster inválido (menos de 2 amostras válidas no total).")


print("\n--- Fim da Análise de Cluster ---")
print("\nAnálise completa. Verifique a pasta 'charts' para os gráficos gerados e o console para as interpretações.")