"""Dicionário de conceitos: marca, nos segmentos das entrevistas, as palavras que
indicam cada conceito do projeto de pesquisa (sociabilidade, pertencimento,
trabalho...) e mede quanto cada conceito aparece.

Complementa o LDA de `src/topicos.py`: o LDA é indutivo (o algoritmo agrupa as
palavras); o dicionário é dedutivo (o grupo define os conceitos e suas palavras).
É o passo de confirmação da computational grounded theory (Nelson, 2020) e
equivale a uma lista de códigos definida antes da codificação (M. Campos, 2024).

Usa os segmentos exportados pelo notebook 05 (`segmentos_topicos.csv`), que já
excluem a fala do entrevistador e têm nomes próprios trocados por [...]."""

from collections import Counter

import numpy as np
import pandas as pd

from src.topicos import FASES, MODELO_SPACY, seg_para_hms
from src.utils import DIR_SAIDA, RAIZ

# ==== Caminhos e parâmetros ====================================================

ARQ_DICIONARIO = RAIZ / "dicionarios" / "conceitos_teste.csv"  # trocar por conceitos.csv quando o grupo tiver a sua
ARQ_SEGMENTOS = DIR_SAIDA / "topicos" / "segmentos_topicos.csv"  # gerado por notebooks/05_topicos.ipynb
DIR_SAIDA_CONCEITOS = DIR_SAIDA / "conceitos"
MIN_OCORRENCIAS = 1  # ocorrências de termos de um conceito para o segmento contar como "menciona o conceito"


# ==== Leitura ==================================================================

def ler_dicionario(caminho=ARQ_DICIONARIO):
    """Lê o dicionário (uma linha por conceito; `termos` separados por espaço).

    Devolve `{conceito: set(termos)}` e a tabela com rótulo, definição, fonte e
    nº de termos. Avisa se um termo estiver em mais de um conceito (ele contaria
    nos dois)."""
    tab = pd.read_csv(caminho, dtype=str, keep_default_na=False).set_index("conceito")
    dicionario = {c: set(t.lower().split()) for c, t in tab["termos"].items()}
    contagem = Counter(t for termos in dicionario.values() for t in termos)
    repetidos = sorted(t for t, n in contagem.items() if n > 1)
    if repetidos:
        print("Aviso: termos em mais de um conceito:", ", ".join(repetidos))
    tab["n_termos"] = [len(dicionario[c]) for c in tab.index]
    return dicionario, tab


def ler_segmentos(caminho=ARQ_SEGMENTOS):
    """Segmentos do notebook 05 (rode o 05 antes)."""
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} não existe: rode notebooks/05_topicos.ipynb antes.")
    return pd.read_csv(caminho)


def colunas_topicos(seg):
    """Colunas de peso dos tópicos do LDA em `segmentos_topicos.csv` ('T1 · ...')."""
    return [c for c in seg.columns if c.startswith("T") and " · " in c]


# ==== Marcação =================================================================

def marcar_conceitos(seg, dicionario):
    """Conta, em cada segmento, as palavras de cada conceito.

    Uma palavra do texto casa com um termo do dicionário se a forma em
    minúsculas, o lema do spaCy ou o lema do simplemma for igual ao termo. Assim
    "amigas", "estudei" e "festas" casam com "amiga", "estudar" e "festa".
    As stopwords do LDA não se aplicam aqui.

    Devolve:
    - ocorrencias: segmento x conceito (nº de palavras do conceito no segmento);
    - termos: segmento x conceito (termos encontrados, para conferir);
    - contagem: conceito, termo, ocorrências no corpus (para achar ambiguidades)."""
    import simplemma
    import spacy

    nlp = spacy.load(MODELO_SPACY, disable=["parser", "ner"])
    conceitos = list(dicionario)
    cont = np.zeros((len(seg), len(conceitos)), dtype=int)
    achados = [[[] for _ in conceitos] for _ in range(len(seg))]
    total = Counter()
    for i, doc in enumerate(nlp.pipe(seg["texto"].astype(str).tolist(), batch_size=32)):
        for tok in doc:
            if not tok.is_alpha:
                continue
            chaves = {tok.lower_, tok.lemma_.lower(), simplemma.lemmatize(tok.lower_, lang="pt").lower()}
            for j, c in enumerate(conceitos):
                casou = chaves & dicionario[c]
                if casou:
                    termo = min(casou)
                    cont[i, j] += 1
                    achados[i][j].append(termo)
                    total[(c, termo)] += 1
    ocorrencias = pd.DataFrame(cont, index=seg.index, columns=conceitos)
    termos = pd.DataFrame([[", ".join(sorted(set(a))) for a in linha] for linha in achados],
                          index=seg.index, columns=conceitos)
    contagem = (pd.DataFrame([(c, t, n) for (c, t), n in total.items()], columns=["conceito", "termo", "ocorrencias"])
                .sort_values(["conceito", "ocorrencias"], ascending=[True, False]).reset_index(drop=True))
    return ocorrencias, termos, contagem


# ==== Medidas ==================================================================

def prevalencia_conceitos(seg, ocorrencias, min_ocorrencias=MIN_OCORRENCIAS):
    """Quanto cada conceito aparece.

    Por entrevista: % dos segmentos que mencionam o conceito (pelo menos
    `min_ocorrencias` palavras dele) e ocorrências por 1.000 palavras. Total,
    grupos e fases são a média das entrevistas (cada entrevistado pesa igual),
    como em `topicos.prevalencia`.

    Devolve (geral, por_entrevista, por_grupo, por_fase); as três últimas em %
    dos segmentos."""
    presente = (ocorrencias >= min_ocorrencias).astype(float)
    ent = seg["id_entrevista"]
    por_entrevista = 100 * presente.groupby(ent).mean()
    por_mil = 1000 * ocorrencias.groupby(ent).sum().div(seg["palavras"].groupby(ent).sum(), axis=0)

    geral = pd.DataFrame({
        "pct_segmentos": por_entrevista.mean(),
        "por_mil_palavras": por_mil.mean(),
        "ocorrencias": ocorrencias.sum(),
        "entrevistas_com_o_conceito": (por_entrevista > 0).sum(),
    })
    grupo = seg.groupby("id_entrevista")["grupo"].first()
    por_grupo = por_entrevista.groupby(grupo).mean().T.reindex(columns=["sustento", "outros"])
    por_fase = (100 * presente.groupby([ent, seg["fase"]]).mean()
                ).groupby(level="fase").mean().T.reindex(columns=list(FASES))
    return geral, por_entrevista, por_grupo, por_fase


def conceitos_por_topico(seg, ocorrencias, min_ocorrencias=MIN_OCORRENCIAS):
    """% dos segmentos dominados por cada tópico do LDA que mencionam cada
    conceito (tópico x conceito). Ajuda a nomear os tópicos e a ver o que o LDA
    juntou sob cada um."""
    presente = (ocorrencias >= min_ocorrencias).astype(float)
    return 100 * presente.groupby(seg["topico_dominante"]).mean()


def trechos_por_conceito(seg, ocorrencias, termos, rotulos, n=3):
    """Os `n` segmentos com mais palavras de cada conceito, com os termos
    encontrados, para conferir se a marcação faz sentido. Contém falas: só
    salvar em Dados/."""
    linhas = []
    for c in ocorrencias.columns:
        for i in ocorrencias[c][ocorrencias[c] > 0].sort_values(ascending=False).index[:n]:
            linhas.append({"conceito": rotulos.get(c, c), "ocorrencias": int(ocorrencias.at[i, c]),
                           "termos_encontrados": termos.at[i, c], "id_entrevista": seg.at[i, "id_entrevista"],
                           "fase": seg.at[i, "fase"], "inicio": seg_para_hms(seg.at[i, "t_ini"]),
                           "texto": seg.at[i, "texto"]})
    return pd.DataFrame(linhas)
