"""Modelagem de tópicos (LDA) das transcrições das entrevistas narrativas.

Segue a lógica da computational grounded theory (Nelson, 2020): (1) detecção de
padrões com o LDA, (2) refinamento interpretativo pela leitura dos trechos mais
típicos de cada tópico e (3) confirmação comparando entrevistas e grupos.

É uma análise prévia, de panorama (Rosenthal, 2014, cap. 7): os tópicos são
descritivos (Campos, cap. 3) e não substituem a reconstrução biográfica de caso,
que lê cada entrevista em sequência. Por isso o pipeline preserva a ordem da fala,
separa o relato principal (sistema de relevância do entrevistado) da fase de
aprofundamento (perguntas do roteiro) e aponta ausências, não só frequências.

Transcrições: saída do faster-whisper, uma fala por linha no formato
`[hh:mm:ss] texto`. Linhas do entrevistador começam com `E:` e são descartadas."""

import re
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.utils import COR_GRADE, COR_SERIE_1, DIR_SAIDA, RAIZ, SUPERFICIE, TINTA_PRIMARIA, TINTA_SECUNDARIA

# ==== Caminhos =================================================================

DIR_TRANSCRICOES = RAIZ / "Dados" / "transcricoes"
ARQ_ENTREVISTAS = DIR_TRANSCRICOES / "entrevistas.csv"
ARQ_TERMOS_IDENTIFICADORES = DIR_TRANSCRICOES / "termos_identificadores.txt"  # git-ignorado: contém nomes
DIR_SAIDA_TOPICOS = DIR_SAIDA / "topicos"

# ==== Parâmetros ===============================================================

PALAVRAS_SEGMENTO = 150      # tamanho-alvo do segmento (~1 min de fala); o segmento é o "documento" do LDA
PALAVRAS_MIN_SEGMENTO = 40   # sobra menor que isso junta ao segmento anterior da mesma resposta
FAIXA_K = range(3, 9)        # nº de tópicos testados; até 8 = nº de cores da paleta categórica
N_PALAVRAS_TOPICO = 10
SEMENTE = 42
N_SEMENTES_ESTABILIDADE = 10  # reajustes com outras sementes para medir a estabilidade dos tópicos
MIN_DF = 2                   # termo precisa aparecer em pelo menos 2 segmentos
MAX_DF = 0.5                 # termo presente em mais da metade dos segmentos não discrimina tópicos
LIMIAR_PRESENCA = 10         # % da fala de uma entrevista para o tópico contar como presente nela
LIMIAR_AUSENCIA = 2          # % da fala abaixo da qual o tópico conta como ausente da entrevista
MIN_SEGMENTOS_TOPICO = 3     # tópico dominante em menos segmentos que isso é "isolado" (Campos, p. 66)
LIMIAR_COOCORRENCIA = 0.2    # peso mínimo de dois tópicos no mesmo segmento para contarem como coocorrentes
FASES = ("relato principal", "aprofundamento")  # resposta à pergunta inicial x perguntas seguintes
CLASSES_GRAMATICAIS = ("NOUN", "VERB", "ADJ")
MODELO_SPACY = "pt_core_news_md"

# Marcadores da fala oral e verbos genéricos que o spaCy não trata como stopword.
MARCADORES_ORAIS = {
    "tipo", "assim", "né", "sabe", "mano", "meu", "aí", "então", "gente", "enfim", "coisa", "coisinha",
    "tá", "tô", "pra", "pro", "pras", "pros", "tava", "tavam", "beleza", "legal", "nossa", "putz", "cara",
    "negócio", "jeito", "vez", "vezes", "parte", "lado", "ponto", "questão", "sentido", "exemplo",
    "momento", "época", "dia", "ano", "anos", "hora", "horas", "mês", "semana", "pouquinho", "monte",
    "ser", "estar", "ter", "haver", "fazer", "ir", "vir", "ficar", "dar", "falar", "dizer", "achar",
    "ver", "saber", "querer", "poder", "conseguir", "acontecer", "passar", "pegar", "virar", "chegar",
    "colocar", "lembrar", "existir", "parecer", "precisar", "deixar", "acabar", "começar", "continuar",
    "entender", "pensar", "olhar", "perceber", "considerar", "ah", "eh", "hum", "uhum", "ok", "sim", "não",
    "verdade", "janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro",
    "outubro", "novembro", "dezembro",
    # genéricos que aparecem na mesma proporção em todas as entrevistas ("eu sinto que...")
    "sentir", "pessoa", "entrar", "sair",
}

# Paleta categórica validada (skill dataviz, referência), ordem fixa: tópico 1 = azul, 2 = laranja...
CORES_TOPICOS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# Rampa sequencial azul (passos 100 a 700) para o heatmap
RAMPA_AZUL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

CORES_FASES = ("#52514e", "#898781")  # neutros: não competem com as cores de grupo e de tópico

RE_LINHA = re.compile(r"^\s*(E:)?\s*\[(\d{1,2}):(\d{2}):(\d{2})\]\s*(E:)?\s*(.*)$")
RE_TACTIQ = re.compile(r"^\s*(?:(\d{1,2}):)?(\d{1,3}):(\d{2})\s+([^:\[\]]{2,80}?):\s*(.*)$")
RE_INICIO_REUNIAO = re.compile(r"Meeting started:\s*(.+?)\s*$", re.MULTILINE)
RE_FRASE = re.compile(r"(?<=[.!?])\s+")
RE_REPETICAO = re.compile(r"\b(\w.{6,118}?\w)(?:[\s,.;!?]+\1\b){2,}", re.IGNORECASE)


# ==== Leitura ==================================================================

def hms_para_seg(hms):
    if pd.isna(hms) or not str(hms).strip():
        return None
    h, m, s = (int(x) for x in str(hms).strip().split(":"))
    return 3600 * h + 60 * m + s


def seg_para_hms(seg):
    seg = int(seg)
    return f"{seg // 3600:02d}:{seg % 3600 // 60:02d}:{seg % 60:02d}"


def _ler_whisper(texto):
    """Formato do faster-whisper: `[hh:mm:ss] texto`, entrevistador marcado com
    `E:`. Linhas sem marca de tempo continuam a fala anterior."""
    linhas = []
    for bruta in texto.splitlines():
        bruta = bruta.strip()
        if not bruta:
            continue
        m = RE_LINHA.match(bruta)
        if m:
            e1, h, mi, s, e2, fala = m.groups()
            linhas.append({"t": 3600 * int(h) + 60 * int(mi) + int(s), "entrevistador": bool(e1 or e2),
                           "texto": fala.strip()})
        elif linhas:
            linhas[-1]["texto"] += " " + bruta.removeprefix("E:").strip()
    return pd.DataFrame(linhas, columns=["t", "entrevistador", "texto"])


def _ler_tactiq(texto, entrevistado):
    """Formato do Tactiq (transcrição de reunião): `mm:ss Nome: fala`, com o
    horário de início no cabeçalho. Quem não é `entrevistado` conta como
    entrevistador (inclui a mensagem automática do Tactiq). Cada turno, que pode
    ter centenas de palavras, é quebrado em frases; o tempo de cada frase é
    interpolado entre o início do turno e o do turno seguinte, pela posição das
    palavras. Devolve as falas e o horário de início da reunião (ou None)."""
    if not entrevistado:
        raise ValueError("Transcrição do Tactiq: preencha a coluna `entrevistado` em entrevistas.csv "
                         "com o nome do entrevistado como aparece na transcrição.")
    m0 = RE_INICIO_REUNIAO.search(texto)
    relogio = pd.to_datetime(m0.group(1), format="%b %d, %Y, %I:%M %p") if m0 else None
    turnos = []
    for bruta in texto.splitlines():
        m = RE_TACTIQ.match(bruta)
        if m:
            h, mi, s, nome, fala = m.groups()
            turnos.append((3600 * int(h or 0) + 60 * int(mi) + int(s),
                           nome.strip().casefold() != entrevistado.strip().casefold(), fala.strip()))
    linhas = []
    for i, (t, entrevistador, fala) in enumerate(turnos):
        t_prox = turnos[i + 1][0] if i + 1 < len(turnos) else t + 5
        frases = [f for f in RE_FRASE.split(fala) if f.strip()]
        total = sum(len(f.split()) for f in frases) or 1
        acumulado = 0
        for frase in frases:
            linhas.append({"t": t + int((t_prox - t) * acumulado / total), "entrevistador": entrevistador,
                           "texto": frase.strip()})
            acumulado += len(frase.split())
    return pd.DataFrame(linhas, columns=["t", "entrevistador", "texto"]), relogio


def ler_transcricao(caminhos, inicio=None, fim=None, entrevistado=None):
    """Uma linha por fala: tempo (s), entrevistador (bool), texto.

    Aceita um arquivo ou uma lista de partes da mesma entrevista, no formato do
    faster-whisper ou do Tactiq (detectado pelo conteúdo). As partes são postas
    numa linha do tempo única: pelo horário de início da reunião quando o
    arquivo informa (Tactiq), senão uma logo depois da outra. Corta por
    `inicio` <= t < `fim` (segundos nessa linha do tempo), para tirar termo de
    consentimento e despedida."""
    if isinstance(caminhos, (str, Path)):
        caminhos = [caminhos]
    partes, t_livre, relogio0 = [], 0, None
    for caminho in caminhos:
        texto = Path(caminho).read_text(encoding="utf-8")
        if RE_INICIO_REUNIAO.search(texto) or any(RE_TACTIQ.match(l) for l in texto.splitlines()):
            df, relogio = _ler_tactiq(texto, entrevistado)
        else:
            df, relogio = _ler_whisper(texto), None
        if relogio is not None and relogio0 is not None:
            desloc = max(int((relogio - relogio0).total_seconds()), t_livre)
        else:
            desloc = t_livre
        relogio0 = relogio0 if relogio0 is not None else relogio
        df["t"] += desloc
        t_livre = int(df["t"].max()) + 1 if len(df) else t_livre
        partes.append(df)
    df = pd.concat(partes, ignore_index=True)
    if inicio is not None:
        df = df[df["t"] >= inicio]
    if fim is not None:
        df = df[df["t"] < fim]
    return df.reset_index(drop=True)


def limpar_texto(texto):
    """Junta repetições consecutivas da mesma frase (3x ou mais, alucinação típica
    do Whisper) numa ocorrência só e normaliza espaços."""
    anterior = None
    while anterior != texto:
        anterior, texto = texto, RE_REPETICAO.sub(r"\1", texto)
    return re.sub(r"\s+", " ", texto).strip()


# ==== Segmentação ==============================================================

def segmentar(falas, palavras_segmento=PALAVRAS_SEGMENTO, palavras_min=PALAVRAS_MIN_SEGMENTO):
    """Agrupa falas consecutivas do entrevistado em segmentos de ~`palavras_segmento`
    palavras, sem atravessar uma intervenção do entrevistador.

    O segmento é só uma aproximação da "unidade de sentido" de Campos (p. 49): não
    atravessa perguntas, mas o corte por nº de palavras não segue mudanças de
    assunto. A pontuação do Whisper não ajuda (poucas linhas terminam em ponto, e a
    pontuação de transcrição é arbitrária, Campos, p. 45). Sobra curta de uma
    resposta junta ao segmento anterior da mesma resposta; resposta inteira mais
    curta que `palavras_min` (ex.: "sim", "isso") é descartada.

    As respostas são numeradas a partir de 1. A resposta 1 é o relato principal
    (resposta à pergunta inicial, organizada pelo próprio entrevistado); as demais
    são a fase de aprofundamento (Rosenthal, 2014, 5.4.3). Por isso `inicio` em
    `entrevistas.csv` deve apontar para o começo da resposta à pergunta inicial."""
    t_proximo = list(falas["t"].iloc[1:]) + [falas["t"].iloc[-1]]
    segmentos, resposta, atual, depois_de_pergunta = [], 0, None, True

    def fechar(seg):
        seg["texto"] = limpar_texto(" ".join(seg.pop("partes")))
        seg["palavras"] = len(seg["texto"].split())
        segmentos.append(seg)

    for (_, f), t_fim in zip(falas.iterrows(), t_proximo):
        if f["entrevistador"]:
            if atual is not None:
                fechar(atual)
                atual = None
            depois_de_pergunta = True
            continue
        if depois_de_pergunta:
            resposta += 1
            depois_de_pergunta = False
        if atual is None:
            atual = {"resposta": resposta, "t_ini": f["t"], "t_fim": t_fim, "partes": []}
        atual["partes"].append(f["texto"])
        atual["t_fim"] = t_fim
        if sum(len(p.split()) for p in atual["partes"]) >= palavras_segmento:
            fechar(atual)
            atual = None
    if atual is not None:
        fechar(atual)

    # sobras curtas: junta ao anterior da mesma resposta, ou descarta
    finais = []
    for seg in segmentos:
        if seg["palavras"] >= palavras_min:
            finais.append(seg)
        elif finais and finais[-1]["resposta"] == seg["resposta"]:
            ant = finais[-1]
            ant["texto"] = limpar_texto(ant["texto"] + " " + seg["texto"])
            ant["palavras"] = len(ant["texto"].split())
            ant["t_fim"] = seg["t_fim"]
    df = pd.DataFrame(finais)
    if df.empty:
        return df
    df["fase"] = np.where(df["resposta"] == 1, FASES[0], FASES[1])
    t0, t1 = df["t_ini"].min(), df["t_fim"].max()
    df["pos_ini"] = (df["t_ini"] - t0) / (t1 - t0)
    df["pos_fim"] = (df["t_fim"] - t0) / (t1 - t0)
    return df


def carregar_corpus(arq_entrevistas=ARQ_ENTREVISTAS):
    """Segmentos de todas as entrevistas listadas em `entrevistas.csv`
    (id_entrevista, arquivo, grupo, inicio, fim, entrevistado). Uma entrevista
    em várias partes lista os arquivos em `arquivo` separados por `|`, na ordem.
    `entrevistado` (nome como aparece na transcrição) só é exigido no formato do
    Tactiq."""
    meta = pd.read_csv(arq_entrevistas, dtype=str, keep_default_na=False)
    partes = []
    for _, e in meta.iterrows():
        arquivos = [DIR_TRANSCRICOES / a.strip() for a in e["arquivo"].split("|")]
        falas = ler_transcricao(arquivos, hms_para_seg(e["inicio"]), hms_para_seg(e["fim"]),
                                e.get("entrevistado", ""))
        seg = segmentar(falas)
        seg.insert(0, "id_entrevista", e["id_entrevista"])
        seg.insert(1, "grupo", e["grupo"])
        seg.insert(2, "seg", range(1, len(seg) + 1))
        partes.append(seg)
    return pd.concat(partes, ignore_index=True)


# ==== Anonimização =============================================================

def ler_termos_identificadores(caminho=ARQ_TERMOS_IDENTIFICADORES):
    if not caminho.exists():
        print(f"Aviso: {caminho} não existe; nenhum termo identificador será removido.")
        return []
    return [l.strip() for l in caminho.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]


def anonimizar(texto, termos):
    """Troca cada termo identificador (palavra inteira, sem diferenciar maiúsculas) por [...]."""
    for termo in sorted(termos, key=len, reverse=True):
        texto = re.sub(rf"(?<!\w){re.escape(termo)}(?!\w)", "[...]", texto, flags=re.IGNORECASE)
    return texto


def pseudonimizar_entrevistas(seg, arq_entrevistas=ARQ_ENTREVISTAS):
    """Troca `id_entrevista` (que contém o código id_resp, ex. 'R069 - outros')
    por 'E1 (outros)', 'E2 (outros)'..., na ordem de `entrevistas.csv`. Use antes
    de montar tabelas e gráficos publicados. Devolve (seg, mapa original -> pseudônimo)."""
    ordem = pd.read_csv(arq_entrevistas, dtype=str, keep_default_na=False)["id_entrevista"].tolist()
    ordem += [e for e in dict.fromkeys(seg["id_entrevista"]) if e not in ordem]
    grupo = seg.groupby("id_entrevista")["grupo"].first()
    presentes = [e for e in ordem if e in grupo.index]
    mapa = {e: f"E{i} ({grupo[e]})" for i, e in enumerate(presentes, 1)}
    return seg.assign(id_entrevista=seg["id_entrevista"].map(mapa)), mapa


def termos_sensiveis_entrevistas(arq_entrevistas=ARQ_ENTREVISTAS):
    """Termos que nunca podem aparecer numa página publicada: ids originais das
    entrevistas, nomes dos entrevistados (e cada parte do nome) e os termos
    identificadores. Para `verificar_sem_dados_pessoais(termos_extras=...)`."""
    meta = pd.read_csv(arq_entrevistas, dtype=str, keep_default_na=False)
    termos = set(meta["id_entrevista"]) | set(ler_termos_identificadores())
    for nome in meta.get("entrevistado", pd.Series(dtype=str)):
        termos |= {nome, *(p for p in nome.split() if len(p) > 3)}
    return sorted(t for t in termos if t.strip())


# ==== Pré-processamento e matriz ===============================================

def lematizar(textos, termos_identificadores=(), classes=CLASSES_GRAMATICAIS):
    """Lemas de substantivos, verbos e adjetivos, sem stopwords, marcadores orais
    e termos identificadores. Devolve uma string por texto.

    Classe gramatical e lema de substantivos/adjetivos vêm do spaCy; o lema dos
    verbos vem do simplemma (dicionário), porque o spaCy pt erra a 1ª pessoa do
    pretérito ("estudei", "fiquei", "fiz"), a forma mais comum numa narrativa
    biográfica."""
    import simplemma
    import spacy

    nlp = spacy.load(MODELO_SPACY, disable=["parser", "ner"])
    excluir = {w.lower() for w in nlp.Defaults.stop_words} | MARCADORES_ORAIS
    excluir |= {tok.lower() for termo in termos_identificadores for tok in re.findall(r"\w+", termo)}
    saida = []
    for doc in nlp.pipe(textos, batch_size=64):
        lemas = []
        for tok in doc:
            lema = (simplemma.lemmatize(tok.lower_, lang="pt") if tok.pos_ == "VERB" else tok.lemma_).lower()
            if (tok.pos_ in classes and tok.is_alpha and len(lema) > 2
                    and tok.lower_ not in excluir and lema not in excluir):
                lemas.append(lema)
        saida.append(" ".join(lemas))
    return saida


def matriz_termos(lemas, min_df=MIN_DF, max_df=MAX_DF):
    """Matriz segmento x termo (contagens) e o vocabulário."""
    from sklearn.feature_extraction.text import CountVectorizer

    vet = CountVectorizer(token_pattern=r"\S+", lowercase=False, min_df=min_df, max_df=max_df)
    X = vet.fit_transform(lemas)
    return X, vet.get_feature_names_out()


def preparar_corpus(arq_entrevistas=ARQ_ENTREVISTAS):
    """Pipeline até a matriz: segmentos, lemas, X e vocabulário. Segmentos que
    ficam sem nenhum termo depois do filtro são retirados."""
    termos = ler_termos_identificadores()
    seg = carregar_corpus(arq_entrevistas)
    seg["texto"] = [anonimizar(t, termos) for t in seg["texto"]]
    seg["lemas"] = lematizar(seg["texto"], termos)
    X, vocab = matriz_termos(seg["lemas"])
    com_termos = np.asarray(X.sum(axis=1)).ravel() > 0
    seg = seg[com_termos].reset_index(drop=True)
    seg.attrs["segmentos_vazios_removidos"] = int((~com_termos).sum())
    return seg, X[com_termos], vocab, termos


# ==== Modelo ===================================================================

def ajustar_lda(X, k, semente=SEMENTE):
    """LDA (Blei et al., 2003) via scikit-learn. Devolve o modelo e theta
    (segmento x tópico, linhas somam 1)."""
    from sklearn.decomposition import LatentDirichletAllocation

    lda = LatentDirichletAllocation(n_components=k, learning_method="batch", max_iter=200,
                                    random_state=semente)
    theta = lda.fit_transform(X)
    return lda, theta / theta.sum(axis=1, keepdims=True)


def top_palavras(modelo, vocab, n=N_PALAVRAS_TOPICO):
    return [list(vocab[np.argsort(comp)[::-1][:n]]) for comp in modelo.components_]


def coerencia_npmi(modelo, X, vocab, n=N_PALAVRAS_TOPICO):
    """NPMI médio entre os pares das top-n palavras de cada tópico, com
    coocorrência medida nos próprios segmentos (-1 = nunca juntas, 0 =
    independentes, 1 = sempre juntas). Devolve um valor por tópico."""
    B = (X > 0).astype(float).tocsc()
    D = B.shape[0]
    idx_vocab = {w: i for i, w in enumerate(vocab)}
    por_topico = []
    for palavras in top_palavras(modelo, vocab, n):
        cols = [idx_vocab[w] for w in palavras]
        valores = []
        for i, j in combinations(cols, 2):
            p_i, p_j = B[:, i].sum() / D, B[:, j].sum() / D
            p_ij = B[:, i].multiply(B[:, j]).sum() / D
            if p_ij == 0:
                valores.append(-1.0)
            elif p_ij == 1:
                valores.append(1.0)
            else:
                valores.append(np.log(p_ij / (p_i * p_j)) / -np.log(p_ij))
        por_topico.append(float(np.mean(valores)))
    return np.array(por_topico)


def estabilidade(X, vocab, k, semente=SEMENTE, n_sementes=N_SEMENTES_ESTABILIDADE, n=N_PALAVRAS_TOPICO):
    """Quanto cada tópico se repete quando o LDA é reajustado com outras sementes.

    Para cada tópico do modelo de referência (semente `semente`), procura em cada
    reajuste o tópico mais parecido e mede a sobreposição das top-n palavras
    (Jaccard: 1 = mesmas palavras, 0 = nenhuma em comum). Devolve a média por
    tópico. Tópico instável depende do acaso da inicialização, não dos dados:
    ainda não está "saturado" (Laperrière, 2008)."""
    ref = [set(p) for p in top_palavras(ajustar_lda(X, k, semente)[0], vocab, n)]
    outras = [s for s in range(n_sementes + 1) if s != semente][:n_sementes]
    medidas = []
    for s in outras:
        reajuste = [set(p) for p in top_palavras(ajustar_lda(X, k, s)[0], vocab, n)]
        medidas.append([max(len(a & b) / len(a | b) for b in reajuste) for a in ref])
    return np.array(medidas).mean(axis=0)


def escolher_k(X, vocab, faixa=FAIXA_K, semente=SEMENTE, min_segmentos=MIN_SEGMENTOS_TOPICO):
    """Diagnóstico do nº de tópicos:
    - coerência NPMI média (maior é melhor);
    - estabilidade média entre sementes (maior é melhor; ver `estabilidade`);
    - perplexidade (menor é melhor; medida nos próprios segmentos de treino);
    - topicos_isolados: tópicos dominantes em menos de `min_segmentos` segmentos.
      Muitos isolados é o sinal de Campos (p. 56) para subir o nível de
      abstração, isto é, reduzir k.
    A escolha final é interpretativa: ler os tópicos dos k candidatos."""
    linhas = []
    for k in faixa:
        lda, theta = ajustar_lda(X, k, semente)
        dominantes = np.bincount(theta.argmax(axis=1), minlength=k)
        linhas.append({"k": k, "coerencia_npmi": coerencia_npmi(lda, X, vocab).mean(),
                       "estabilidade": estabilidade(X, vocab, k, semente).mean(),
                       "perplexidade": lda.perplexity(X),
                       "topicos_isolados": int((dominantes < min_segmentos).sum())})
    return pd.DataFrame(linhas).set_index("k")


def chave_topico(palavras):
    """Identificador estável de um tópico: suas 3 primeiras palavras-chave."""
    return ", ".join(palavras[:3])


def rotulos_topicos(modelo, vocab, rotulos=None):
    """'T1 · rótulo' quando o tópico tem rótulo em `rotulos`, senão 'T1 · 3 primeiras palavras'.

    `rotulos` é indexado pelas 3 primeiras palavras-chave ({"ensino, médio, técnico":
    "Ensino médio técnico"}), não pelo número: a numeração muda quando o modelo é
    reajustado com novas entrevistas, e assim um rótulo nunca cai no tópico errado.
    Rótulos cujas palavras não aparecem mais são listados num aviso."""
    rotulos = rotulos or {}
    chaves = [chave_topico(p) for p in top_palavras(modelo, vocab, 3)]
    sobrando = set(rotulos) - set(chaves)
    if sobrando:
        print("Aviso: rótulos sem tópico correspondente nesta rodada (revise ROTULOS_TOPICOS):",
              "; ".join(sorted(sobrando)))
    return [f"T{i + 1} · {rotulos.get(c) or c}" for i, c in enumerate(chaves)]


def tabela_topicos(modelo, X, vocab, n=N_PALAVRAS_TOPICO, semente=SEMENTE):
    """Palavras-chave, coerência e estabilidade de cada tópico."""
    return pd.DataFrame({
        "topico": [f"T{i + 1}" for i in range(modelo.n_components)],
        "palavras_chave": [", ".join(p) for p in top_palavras(modelo, vocab, n)],
        "coerencia_npmi": coerencia_npmi(modelo, X, vocab, n).round(3),
        "estabilidade": estabilidade(X, vocab, modelo.n_components, semente, n=n).round(2),
    }).set_index("topico")


# ==== Prevalência ==============================================================

def _pct_fala(seg, theta, nomes, por):
    """% da fala de cada tópico dentro de cada combinação das colunas `por`
    (média de theta ponderada pelo nº de palavras dos segmentos)."""
    pesos = pd.DataFrame(theta * seg["palavras"].to_numpy()[:, None], columns=nomes)
    soma = pesos.groupby([seg[c] for c in por]).sum()
    return 100 * soma.div(seg.groupby(por)["palavras"].sum(), axis=0)


def prevalencia(seg, theta, nomes, limiar_presenca=LIMIAR_PRESENCA, limiar_ausencia=LIMIAR_AUSENCIA,
                min_segmentos=MIN_SEGMENTOS_TOPICO):
    """Quanto cada tópico ocupa das conversas, e onde ele falta.

    Em cada entrevista, a % da fala de um tópico é a média de theta ponderada
    pelo nº de palavras dos segmentos. Totais, grupos e fases são a média das
    entrevistas (cada entrevistado pesa igual, independentemente de quanto falou).

    Devolve (geral, por_entrevista, por_grupo, por_fase):
    - geral: % da fala; nº de segmentos em que o tópico é o dominante; `isolado`
      se dominante em menos de `min_segmentos` segmentos (Campos, p. 66: avaliar
      antes de descartar; para Rosenthal, o caso singular também é dado); nº de
      entrevistas em que o tópico está presente (>= `limiar_presenca` % da fala)
      e ausente (< `limiar_ausencia` %);
    - por_entrevista: entrevista x tópico (% da fala);
    - por_grupo: tópico x grupo, colunas sustento e outros;
    - por_fase: tópico x fase, colunas relato principal e aprofundamento. A
      frequência no aprofundamento reflete em parte o roteiro (Campos, p. 73); o
      relato principal mostra o que o entrevistado trouxe por conta própria."""
    por_entrevista = _pct_fala(seg, theta, nomes, ["id_entrevista"])

    dominante = pd.Series(np.bincount(theta.argmax(axis=1), minlength=len(nomes)), index=nomes)
    geral = pd.DataFrame({
        "pct_fala": por_entrevista.mean(),
        "segmentos_dominante": dominante,
        "isolado": dominante < min_segmentos,
        "entrevistas_presente": (por_entrevista >= limiar_presenca).sum(),
        "entrevistas_ausente": (por_entrevista < limiar_ausencia).sum(),
    })

    grupo = seg.groupby("id_entrevista")["grupo"].first()
    por_grupo = por_entrevista.groupby(grupo).mean().T.reindex(columns=["sustento", "outros"])
    por_fase = (_pct_fala(seg, theta, nomes, ["id_entrevista", "fase"])
                .groupby(level="fase").mean().T.reindex(columns=list(FASES)))
    return geral, por_entrevista, por_grupo, por_fase


def coocorrencia(theta, nomes, limiar=LIMIAR_COOCORRENCIA):
    """Em quantos segmentos cada par de tópicos aparece junto (ambos com peso >=
    `limiar`). É a "densidade" de Campos (p. 73): um mesmo trecho pode remeter a
    vários conceitos (Laperrière, 2008). Devolve a matriz tópico x tópico (a
    diagonal é o nº de segmentos com o tópico) e a densidade de cada tópico
    (com quantos outros tópicos ele coocorre)."""
    presente = (theta >= limiar).astype(int)
    tab = pd.DataFrame(presente.T @ presente, index=nomes, columns=nomes)
    fora_diagonal = tab.where(~np.eye(len(nomes), dtype=bool), 0)
    return tab, (fora_diagonal > 0).sum(axis=1).rename("densidade")


def contrastes(por_entrevista, seg):
    """Pares de entrevistas ordenados pela distância entre seus perfis de tópicos
    (Jensen-Shannon, 0 = mesmos tópicos nas mesmas proporções, 1 = nada em comum).
    Apoia a escolha de casos para comparação por contraste mínimo e máximo
    (Rosenthal, 2014, 3.2.4); a semelhança é temática, não biográfica."""
    from scipy.spatial.distance import jensenshannon

    grupo = seg.groupby("id_entrevista")["grupo"].first()
    P = por_entrevista / 100
    linhas = [{"entrevista_a": a, "entrevista_b": b, "grupo_a": grupo[a], "grupo_b": grupo[b],
               "distancia": float(jensenshannon(P.loc[a], P.loc[b], base=2))}
              for a, b in combinations(P.index, 2)]
    if not linhas:
        return pd.DataFrame(columns=["entrevista_a", "entrevista_b", "grupo_a", "grupo_b", "distancia"])
    return pd.DataFrame(linhas).sort_values("distancia").reset_index(drop=True)


def sequencia_tematica(seg, theta, fase=FASES[0]):
    """Ordem em que os tópicos dominantes aparecem em cada entrevista (repetições
    seguidas contam uma vez), por padrão só no relato principal. Apoia a pergunta
    da análise do campo temático (Rosenthal, 2014, 6.2.3): por que o entrevistado
    começa por esse tema e segue nessa ordem?"""
    dominante = pd.Series(theta.argmax(axis=1), index=seg.index)
    sel = seg if fase is None else seg[seg["fase"] == fase]
    saida = {}
    for ent, sub in sel.groupby("id_entrevista", sort=False):
        topicos = [f"T{d + 1}" for d in dominante[sub.index]]
        saida[ent] = " → ".join(t for i, t in enumerate(topicos) if i == 0 or t != topicos[i - 1])
    return pd.Series(saida, name="sequencia")


def trechos_representativos(seg, theta, nomes, n=5):
    """Os `n` segmentos com maior peso em cada tópico, para ler, validar e nomear
    o tópico (passo interpretativo). Contém falas: só salvar em Dados/."""
    linhas = []
    for k, nome in enumerate(nomes):
        for i in np.argsort(theta[:, k])[::-1][:n]:
            linhas.append({"topico": nome, "peso": round(float(theta[i, k]), 3),
                           "id_entrevista": seg.at[i, "id_entrevista"], "fase": seg.at[i, "fase"],
                           "inicio": seg_para_hms(seg.at[i, "t_ini"]), "texto": seg.at[i, "texto"]})
    return pd.DataFrame(linhas)


# ==== Gráficos =================================================================

def _eixo_limpo(ax):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def grafico_escolha_k(diag):
    """Coerência, estabilidade e perplexidade por k, em painéis separados (sem eixo duplo)."""
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.2))
    for ax, col, titulo in [(axs[0], "coerencia_npmi", "Coerência NPMI (maior é melhor)"),
                            (axs[1], "estabilidade", "Estabilidade entre sementes (maior é melhor)"),
                            (axs[2], "perplexidade", "Perplexidade (menor é melhor)")]:
        ax.plot(diag.index, diag[col], color=COR_SERIE_1, linewidth=2, marker="o", markersize=7,
                markeredgecolor=SUPERFICIE, markeredgewidth=2)
        ax.set_title(titulo)
        ax.set_xlabel("nº de tópicos (k)")
        ax.set_xticks(list(diag.index))
        ax.yaxis.grid(True, color=COR_GRADE, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def heatmap(tab, titulo, abreviar_linhas=False):
    """Tabela em rampa sequencial azul, com o valor escrito na célula (o relatório
    é estático). Células NaN ficam em branco. Colunas (e linhas, se
    `abreviar_linhas`) com rótulo 'T1 · ...' aparecem só como 'T1'."""
    cmap = LinearSegmentedColormap.from_list("azul", RAMPA_AZUL)
    cmap.set_bad(SUPERFICIE)
    n_lin, n_col = tab.shape
    fig, ax = plt.subplots(figsize=(1.1 * n_col + 2.5, 0.45 * n_lin + 1.6))
    valores = tab.to_numpy(dtype=float)
    vmax = max(np.nanmax(valores) if np.isfinite(valores).any() else 1, 1)
    ax.imshow(np.ma.masked_invalid(valores), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for i in range(n_lin):
        for j in range(n_col):
            v = valores[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9,
                        color="#ffffff" if v > 0.55 * vmax else TINTA_PRIMARIA)
    curto = lambda rotulos: [str(r).split(" · ")[0] for r in rotulos]
    ax.set_xticks(range(n_col), curto(tab.columns))
    ax.set_yticks(range(n_lin), curto(tab.index) if abreviar_linhas else tab.index)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, n_col), minor=True)
    ax.set_yticks(np.arange(-0.5, n_lin), minor=True)
    ax.grid(which="minor", color=SUPERFICIE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_title(titulo)
    fig.tight_layout()
    return fig


def faixas_topico_dominante(seg, theta, nomes, titulo="Tópico dominante ao longo de cada entrevista"):
    """Cada entrevista é uma faixa (início -> fim da fala do entrevistado); cada
    segmento é pintado com a cor do seu tópico dominante. O traço vertical marca o
    fim do relato principal (resposta à pergunta inicial)."""
    entrevistas = list(dict.fromkeys(seg["id_entrevista"]))
    dominante = theta.argmax(axis=1)
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(entrevistas) + 1.6))
    for y, ent in enumerate(entrevistas):
        sub = seg.index[seg["id_entrevista"] == ent]
        for i in sub:
            ax.barh(y, seg.at[i, "pos_fim"] - seg.at[i, "pos_ini"], left=seg.at[i, "pos_ini"], height=0.6,
                    color=CORES_TOPICOS[dominante[i]], edgecolor=SUPERFICIE, linewidth=1.5)
        relato = seg.loc[sub][seg.loc[sub, "fase"] == FASES[0]]
        if not relato.empty:
            ax.vlines(relato["pos_fim"].max(), y - 0.42, y + 0.42, color=TINTA_PRIMARIA, linewidth=1.5)
    ax.set_yticks(range(len(entrevistas)), entrevistas)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("posição na entrevista (% do tempo de fala do entrevistado)")
    _eixo_limpo(ax)
    alcas = [Patch(color=CORES_TOPICOS[k], label=n) for k, n in enumerate(nomes)]
    alcas.append(Line2D([], [], color=TINTA_PRIMARIA, linewidth=1.5, label="fim do relato principal"))
    ax.legend(handles=alcas, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1), labelcolor=TINTA_SECUNDARIA)
    ax.set_title(titulo)
    fig.tight_layout()
    return fig
