"""Funções de leitura, limpeza, classificação e seleção das respostas do
questionário de triagem (Estudantes trabalhadores - Ciências Sociais FFLCH-USP)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==== Caminhos ===============================================================

RAIZ = Path(__file__).resolve().parents[1]
ARQ_RESPOSTAS = RAIZ / "Dados" / "respostas_formulario.csv"
DIR_SAIDA = RAIZ / "Dados" / "saida"

# ==== Critérios de seleção (projeto de pesquisa, seção 2) =====================

IDADE_MAX = 25
SEMESTRE_MIN, SEMESTRE_MAX = 3, 8
TURNOS_ELEGIVEIS = ("Noturno",)  # critério original do projeto; vespertino foi testado como alternativa (ver sensibilidade)
MIN_POR_GRUPO = 5

# Pesos da distância entre candidatos (Gower ponderada) usada na seleção.
# Categóricos: 0 se iguais, 1 se diferentes. Ordinais: diferença normalizada em 0-1.
# Vínculo, motivo e área pesam mais: são o que mais muda a experiência de conciliar
# trabalho e curso. O grupo (sustento/outros) já é definido por dependência e motivo.
PESOS_DISTANCIA = {
    "vinculo_cat": 3,
    "motivo_cat": 3,
    "area_cat": 3,
    "dependencia_cat": 1,
    "turno": 1,
    "semestre_num": 1,
    "idade_num": 1,
    "desloc_trabalho": 1,
    "desloc_univ": 1,
}

# ==== População de referência (Anuário USP 2025, Tab. 2.01, matriculados 2º sem.) ====

POP_CS_2025 = {
    "Bacharelado (noturno)": ("Noturno", 251),
    "Bacharelado e Licenciatura (noturno)": ("Noturno", 201),
    "Bacharelado (vespertino)": ("Vespertino", 222),
    "Bacharelado e Licenciatura (vespertino)": ("Vespertino", 209),
    "Licenciatura (integral)": ("Integral", 76),
}
POP_CS_2025_CADASTRADOS = 1066  # matriculados + não-matriculados/trancamentos

# ==== Colunas do formulário ===================================================

# trecho do cabeçalho original -> nome curto
COLUNAS = {
    "Carimbo de data/hora": "data_hora",
    "TERMO DE CONSENTIMENTO": "consentimento",
    "Qual é a sua idade": "idade",
    "matriculado(a) no curso": "matriculado",
    "Em qual semestre": "semestre",
    "Em qual período": "turno",
    "exerce alguma atividade remunerada": "trabalha",
    "principal vínculo": "vinculo",
    "Em qual área": "area",
    "em que medida você depende": "dependencia",
    "principal motivo": "motivo",
    "deslocamento diário relacionado ao trabalho": "desloc_trabalho",
    "interesse em participar de uma entrevista": "aceita_entrevista",
    "informe seu e-mail": "email",
    "deslocamento diário relacionado à universidade": "desloc_univ",
    "telefone": "telefone",
}

COLUNAS_PESSOAIS = ["email", "telefone"]

# ==== Categorias ordenadas =====================================================

DEPENDENCIA_ORDEM = ["Integral", "Bastante", "Parcial", "Pouca", "Nenhuma"]
DEPENDENCIA_MAPA = {
    "Dependo integralmente": "Integral",
    "Dependo bastante": "Bastante",
    "Dependo parcialmente": "Parcial",
    "Dependo pouco": "Pouca",
    "Não dependo": "Nenhuma",
}

MOTIVO_MAPA = {
    "Garantir meu próprio sustento": "Garantir o próprio sustento",
    "Garantir meu sustento e de dependentes": "Garantir o próprio sustento",
    "Contribuir financeiramente": "Contribuir com o sustento da família",
    "Adquirir experiência": "Experiência profissional / carreira",
    "Ter maior independência": "Independência financeira",
    "Gastos com alimentação": "Independência financeira",
    "Complementar minha renda": "Complementar a renda",
    "Financiar minha formação": "Financiar a formação",
}
MOTIVOS_SUSTENTO = ("Garantir o próprio sustento", "Contribuir com o sustento da família")

VINCULO_MAPA = {
    "Emprego com carteira": "CLT",
    "Estágio remunerado (6h)": "Estágio 6h",
    "Estágio remunerado (4h)": "Estágio 4h",
    "Estágio remunerado de": "Estágio (outra carga)",
    "Estagio remunerado": "Estágio (outra carga)",
    "Pessoa Jurídica": "PJ",
    "Bolsa": "Bolsa (pesquisa, extensão, monitoria, trabalho)",
    "Trabalho autônomo": "Autônomo / freelancer",
    "Emprego sem carteira": "Sem carteira",
    "Servidor": "Servidor(a) público(a)",
}

DESLOC_ORDEM = [
    "Menos de 1 hora",
    "Entre 1 hora e 2 horas",
    "Entre 2 horas e 3 horas",
    "Entre 3 horas e 4 horas",
    "Mais de 4 horas",
    "Não realizo esse deslocamento diariamente",
]

# ==== Estilo dos gráficos (paleta de referência validada, skill dataviz) =======

COR_SERIE_1 = "#2a78d6"  # azul
COR_SERIE_2 = "#eb6834"  # laranja
CORES_GRUPO = {"sustento": COR_SERIE_1, "outros": COR_SERIE_2}
TINTA_PRIMARIA = "#0b0b0b"
TINTA_SECUNDARIA = "#52514e"
TINTA_MUTED = "#898781"
COR_GRADE = "#e1e0d9"
COR_EIXO = "#c3c2b7"
SUPERFICIE = "#fcfcfb"


def estilo_graficos():
    plt.rcParams.update({
        "figure.facecolor": SUPERFICIE,
        "axes.facecolor": SUPERFICIE,
        "axes.edgecolor": COR_EIXO,
        "axes.labelcolor": TINTA_SECUNDARIA,
        "axes.titlecolor": TINTA_PRIMARIA,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.color": TINTA_MUTED,
        "ytick.color": TINTA_SECUNDARIA,
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "figure.dpi": 110,
    })


# ==== Leitura e limpeza ========================================================

def _mapear_prefixo(valor, mapa):
    """Devolve o rótulo do primeiro trecho do mapa contido no valor (ou o próprio valor)."""
    if pd.isna(valor):
        return valor
    for trecho, rotulo in mapa.items():
        if trecho.lower() in valor.lower():
            return rotulo
    return valor


def carregar_respostas(caminho=ARQ_RESPOSTAS):
    df = pd.read_csv(caminho, dtype=str, keep_default_na=False)
    renomear = {}
    for col in df.columns:
        for trecho, nome in COLUNAS.items():
            if trecho in col:
                renomear[col] = nome
                break
    df = df.rename(columns=renomear)
    faltando = set(COLUNAS.values()) - set(df.columns)
    assert not faltando, f"Colunas não encontradas no CSV: {faltando}"

    df = df.apply(lambda s: s.str.strip())
    df["data_hora"] = pd.to_datetime(df["data_hora"], format="%d/%m/%Y %H:%M:%S")
    df = df.sort_values("data_hora").reset_index(drop=True)

    # mesma pessoa respondendo mais de uma vez (mesmo e-mail): fica só a resposta mais recente
    email = df["email"].str.lower()
    repetida = email.ne("") & email.duplicated(keep="last")
    df = df[~repetida].reset_index(drop=True)
    df.attrs["respostas_duplicadas_removidas"] = int(repetida.sum())

    df.insert(0, "id_resp", [f"R{i:03d}" for i in range(1, len(df) + 1)])
    return df


def limpar(df):
    df = df.copy()
    # idade: "30 a 39 anos" e acima viram NaN (sabidamente > IDADE_MAX)
    df["idade_num"] = pd.to_numeric(df["idade"].str.extract(r"^(\d+) anos$")[0], errors="coerce")
    df["idade_faixa"] = pd.cut(
        df["idade_num"].fillna(99), [0, 20, 22, 25, 29, 999],
        labels=["18-20", "21-22", "23-25", "26-29", "30 ou mais"],
    )
    # semestre: "Acima do 8º semestre" -> 9
    df["semestre_num"] = pd.to_numeric(df["semestre"].str.extract(r"^(\d+)")[0], errors="coerce").fillna(9).astype(int)
    df["trabalha"] = df["trabalha"].eq("Sim")
    df["aceita_entrevista"] = df["aceita_entrevista"].str.startswith("Sim") & df["email"].ne("")

    df["vinculo_cat"] = df["vinculo"].map(lambda v: _mapear_prefixo(v, VINCULO_MAPA))
    df["dependencia_cat"] = pd.Categorical(
        df["dependencia"].map(lambda v: _mapear_prefixo(v, DEPENDENCIA_MAPA)), DEPENDENCIA_ORDEM, ordered=True
    )
    df["motivo_cat"] = df["motivo"].map(lambda v: _mapear_prefixo(v, MOTIVO_MAPA))

    contagem_area = df["area"].value_counts()
    df["area_cat"] = df["area"].where(df["area"].map(contagem_area) > 1, "Outras")
    for col in ["desloc_trabalho", "desloc_univ"]:
        df[col] = pd.Categorical(df[col], DESLOC_ORDEM, ordered=True)

    df.loc[~df["trabalha"], ["vinculo_cat", "dependencia_cat", "motivo_cat", "area_cat"]] = pd.NA
    return df


# ==== Classificação: "sustento" x "outros motivos" ==============================

def classificar_grupo(df):
    """Dependência integral/bastante -> sustento; pouca/nenhuma -> outros;
    parcial -> decide pelo motivo declarado. Marca `revisar` quando os dois
    indicadores apontam para lados opostos."""
    df = df.copy()
    dep = df["dependencia_cat"].astype(object)
    motivo_sustento = df["motivo_cat"].isin(MOTIVOS_SUSTENTO)

    dep_alta = dep.isin(["Integral", "Bastante"])
    dep_baixa = dep.isin(["Pouca", "Nenhuma"])
    df["grupo"] = pd.NA
    df.loc[dep_alta, "grupo"] = "sustento"
    df.loc[dep_baixa, "grupo"] = "outros"
    df.loc[dep.eq("Parcial"), "grupo"] = motivo_sustento[dep.eq("Parcial")].map({True: "sustento", False: "outros"})
    df["revisar"] = (dep_alta & ~motivo_sustento) | (dep_baixa & motivo_sustento)
    df.loc[~df["trabalha"], ["grupo", "revisar"]] = [pd.NA, False]
    return df


# ==== Critérios de elegibilidade ================================================

def aplicar_criterios(df, idade_max=IDADE_MAX, turnos=TURNOS_ELEGIVEIS,
                      semestre_min=SEMESTRE_MIN, semestre_max=SEMESTRE_MAX):
    df = df.copy()
    df["c_trabalha"] = df["trabalha"]
    df["c_idade"] = df["idade_num"].le(idade_max)
    df["c_turno"] = df["turno"].isin(turnos)
    df["c_semestre"] = df["semestre_num"].between(semestre_min, semestre_max)
    df["c_aceita"] = df["aceita_entrevista"]
    df["elegivel"] = df[["c_trabalha", "c_idade", "c_turno", "c_semestre", "c_aceita"]].all(axis=1)
    return df


def preparar(caminho=ARQ_RESPOSTAS):
    """Pipeline completo: leitura, limpeza, classificação e critérios."""
    return aplicar_criterios(classificar_grupo(limpar(carregar_respostas(caminho))))


def funil(df):
    etapas = [
        ("Respostas", pd.Series(True, index=df.index)),
        ("Exerce atividade remunerada", df["c_trabalha"]),
        (f"Até {IDADE_MAX} anos", df["c_idade"]),
        ("Turno " + " ou ".join(TURNOS_ELEGIVEIS).lower(), df["c_turno"]),
        (f"Do {SEMESTRE_MIN}º ao {SEMESTRE_MAX}º semestre", df["c_semestre"]),
        ("Aceita entrevista (com e-mail)", df["c_aceita"]),
    ]
    filtro = pd.Series(True, index=df.index)
    linhas = []
    for nome, cond in etapas:
        filtro = filtro & cond
        linhas.append({
            "etapa": nome,
            "n": int(filtro.sum()),
            "sustento": int((filtro & df["grupo"].eq("sustento")).sum()),
            "outros": int((filtro & df["grupo"].eq("outros")).sum()),
        })
    return pd.DataFrame(linhas)


def sensibilidade(df):
    """Tamanho dos grupos elegíveis sob variações dos critérios."""
    cenarios = {
        "Adotado (projeto original: só noturno)": dict(),
        "Adotado + vespertino": dict(turnos=("Noturno", "Vespertino")),
        "Adotado + 2º semestre": dict(semestre_min=2),
        "Adotado + acima do 8º semestre": dict(semestre_max=9),
        "Adotado + até 27 anos": dict(idade_max=27),
        "Todos os relaxamentos": dict(turnos=("Noturno", "Vespertino"), semestre_min=2, semestre_max=9, idade_max=27),
    }
    linhas = []
    for nome, kw in cenarios.items():
        e = aplicar_criterios(df, **kw)
        el = e[e["elegivel"]]
        linhas.append({
            "cenário": nome,
            "elegíveis": len(el),
            "sustento": int(el["grupo"].eq("sustento").sum()),
            "outros": int(el["grupo"].eq("outros").sum()),
        })
    return pd.DataFrame(linhas)


def resumo_sensibilidade(df):
    """Candidatos em `outros` sob três cenários: critérios adotados (só noturno),
    adotados + vespertino e adotados + 2º semestre. Alimenta os textos dos notebooks."""
    s = sensibilidade(df)
    return int(s.iloc[0]["outros"]), int(s.iloc[1]["outros"]), int(s.iloc[2]["outros"])


def situacao_minimo(n, minimo=MIN_POR_GRUPO):
    if n < minimo:
        return f"abaixo do mínimo de {minimo} previsto no projeto"
    if n == minimo:
        return f"exatamente o mínimo de {minimo} previsto no projeto, sem nenhum reserva para recusas"
    return f"acima do mínimo de {minimo} previsto no projeto"


# ==== Representatividade frente ao Anuário ======================================

def representatividade(df):
    """Compara a distribuição por turno da amostra com a população do curso.

    Devolve a tabela por turno, o teste qui-quadrado de aderência (só noturno e
    vespertino, únicos turnos oferecidos no formulário) e a margem de erro que
    uma amostra aleatória simples do mesmo tamanho teria (apenas ilustrativa)."""
    from scipy.stats import chisquare

    pop = pd.Series({nome: n for nome, (_, n) in POP_CS_2025.items()})
    pop_turno = pd.Series([t for t, _ in POP_CS_2025.values()], index=pop.index)
    tab = pd.DataFrame({
        "populacao": pop.groupby(pop_turno).sum(),
        "respostas": df["turno"].value_counts(),
    }).reindex(["Noturno", "Vespertino", "Integral"]).fillna(0).astype(int)
    tab["% populacao"] = 100 * tab["populacao"] / tab["populacao"].sum()
    tab["% respostas"] = 100 * tab["respostas"] / tab["respostas"].sum()
    tab["cobertura (%)"] = 100 * tab["respostas"] / tab["populacao"]
    tab.loc["Total"] = [
        tab["populacao"].sum(), tab["respostas"].sum(), 100, 100,
        100 * tab["respostas"].sum() / tab["populacao"].sum(),
    ]
    tab[["populacao", "respostas"]] = tab[["populacao", "respostas"]].astype(int)

    nv = tab.loc[["Noturno", "Vespertino"]]
    esperado = nv["respostas"].sum() * nv["populacao"] / nv["populacao"].sum()
    qui2, p = chisquare(nv["respostas"], esperado)

    n, N = len(df), pop.sum()
    margem = 1.96 * (0.25 / n) ** 0.5 * ((N - n) / (N - 1)) ** 0.5
    return tab, {"qui2": qui2, "p": p, "esperado_noturno": esperado["Noturno"], "margem_pp": 100 * margem}


# ==== Seleção por variação máxima ===============================================

def _distancia_gower(sub, pesos=PESOS_DISTANCIA):
    """Matriz de distância (0-1) entre os candidatos de `sub`, média ponderada por
    atributo. Deslocamento 'não realizo diariamente' é categoria própria."""
    n = len(sub)
    total = np.zeros((n, n))
    for col, peso in pesos.items():
        v = sub[col].to_numpy()
        if col in ("vinculo_cat", "motivo_cat", "area_cat", "turno"):
            d = (v[:, None] != v[None, :]).astype(float)
        else:
            if col == "dependencia_cat":
                num = np.array([DEPENDENCIA_ORDEM.index(x) for x in v], dtype=float)
                sem_valor = np.zeros(n, dtype=bool)
            elif col.startswith("desloc"):
                idx = np.array([DESLOC_ORDEM.index(x) for x in v], dtype=float)
                sem_valor = idx == DESLOC_ORDEM.index(DESLOC_ORDEM[-1])
                num = np.where(sem_valor, 0, idx)
            else:
                num = v.astype(float)
                sem_valor = np.zeros(n, dtype=bool)
            amplitude = np.ptp(num[~sem_valor]) if (~sem_valor).any() else 0
            d = np.abs(num[:, None] - num[None, :]) / (amplitude or 1)
            d = np.where(sem_valor[:, None] | sem_valor[None, :],
                         (sem_valor[:, None] != sem_valor[None, :]).astype(float), d)
        total += peso * d
    return total / sum(pesos.values())


def selecionar(df, n_titulares=MIN_POR_GRUPO, pesos=PESOS_DISTANCIA):
    """Seleção por diferença máxima dentro de cada grupo.

    Ordens 1 e 2: o par mais distante entre si (distância de Gower ponderada,
    `PESOS_DISTANCIA`), para que as duas primeiras entrevistas já contrastem.
    Demais ordens: farthest-first (entra o candidato cuja menor distância aos já
    escolhidos é a maior). Casos `revisar` (grupo ambíguo) só entram quando não
    houver alternativa. Os primeiros `n_titulares` são titulares; os demais,
    reservas na ordem."""
    el = df[df["elegivel"]].copy()
    partes = []
    for grupo, sub in el.groupby("grupo"):
        sub = sub.sort_values("id_resp")
        dist = _distancia_gower(sub, pesos)
        revisar = sub["revisar"].astype(bool).to_numpy()
        n = len(sub)

        # par inicial: só sem `revisar`, se houver pelo menos 2 assim
        pool = np.flatnonzero(~revisar) if (~revisar).sum() >= 2 else np.arange(n)
        if len(pool) >= 2:
            bloco = dist[np.ix_(pool, pool)]
            i, j = np.unravel_index(np.argmax(np.triu(bloco, 1)), bloco.shape)  # empate -> menor id
            ordem = [pool[i], pool[j]]
        else:
            ordem = list(range(min(n, 2)))

        while len(ordem) < n:
            resto = [k for k in range(n) if k not in ordem]
            # sem `revisar` primeiro; depois a maior menor-distância aos escolhidos
            melhor = max(resto, key=lambda k: (not revisar[k], dist[k, ordem].min(), -k))
            ordem.append(melhor)

        res = sub.iloc[ordem].copy()
        res["ordem"] = range(1, n + 1)
        res["status"] = ["titular" if o <= n_titulares else "reserva" for o in res["ordem"]]
        partes.append(res)
    return pd.concat(partes)


# ==== Gráficos ==================================================================

def barras(contagem, titulo, ax=None, cor=COR_SERIE_1, ordenar=True):
    """Barras horizontais de uma série, com o valor rotulado ao fim de cada barra
    (o relatório é estático, sem tooltip)."""
    contagem = contagem.sort_values() if ordenar else contagem.iloc[::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 0.38 * len(contagem) + 0.9))
    ax.barh(contagem.index.astype(str), contagem.values, color=cor, height=0.62)
    for i, v in enumerate(contagem.values):
        ax.text(v + contagem.max() * 0.015, i, f"{v}", va="center", color=TINTA_SECUNDARIA, fontsize=9)
    ax.set_title(titulo)
    ax.xaxis.grid(True, color=COR_GRADE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, contagem.max() * 1.12)
    return ax


def barras_por_grupo(tab, titulo, ax=None, series=("sustento", "outros"), cores=(COR_SERIE_1, COR_SERIE_2)):
    """Barras horizontais agrupadas de duas séries (por padrão sustento x outros), em %."""
    tab = tab.iloc[::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 0.55 * len(tab) + 1.1))
    altura = 0.38
    y = range(len(tab))
    for k, (serie, cor) in enumerate(zip(series, cores)):
        pos = [i + (altura / 2 + 0.02) * (1 if k == 0 else -1) for i in y]
        ax.barh(pos, tab[serie], height=altura, color=cor, label=serie)
    ax.set_yticks(list(y), tab.index.astype(str))
    ax.set_title(titulo)
    ax.xaxis.grid(True, color=COR_GRADE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="lower right", labelcolor=TINTA_SECUNDARIA)
    return ax


# ==== Trava de privacidade para o que é publicado ===============================

def verificar_sem_dados_pessoais(caminho_html, caminho_csv=ARQ_RESPOSTAS, termos_extras=()):
    """Falha (e apaga o arquivo) se o HTML contiver qualquer dado pessoal.

    Procura: (1) e-mails, telefones e identificadores de e-mail (que costumam
    conter o nome) exatamente como aparecem no CSV de respostas; (2) padrões
    genéricos de e-mail e de telefone brasileiro; (3) os códigos id_resp (R001…),
    que permitiriam cruzar a página com as listas de contato; (4) `termos_extras`
    (nomes de entrevistados, termos identificadores), como palavra inteira e sem
    diferenciar maiúsculas. A mensagem de erro dá só a categoria, nunca o termo."""
    import re

    caminho_html = Path(caminho_html)
    html = re.sub(r"data:image/[a-z+]+;base64,[A-Za-z0-9+/=]+", "", caminho_html.read_text(encoding="utf-8"))
    html_baixo = html.lower()
    so_digitos = re.sub(r"\D", "", html)

    brutas = pd.read_csv(caminho_csv, dtype=str, keep_default_na=False)
    emails = [v.strip().lower() for v in brutas.filter(like="e-mail").stack() if v.strip()]
    telefones = [re.sub(r"\D", "", v) for v in brutas.filter(like="telefone").stack() if re.sub(r"\D", "", v)]

    achados = []
    for e in emails:
        if e in html_baixo or e.split("@")[0] in html_baixo:
            achados.append("e-mail ou identificador de e-mail do CSV")
    for t in telefones:
        if len(t) >= 8 and t in so_digitos:
            achados.append("telefone do CSV")
    if re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", html):
        achados.append("padrão de e-mail")
    if re.search(r"\(?\b\d{2}\)?[\s-]?9?\d{4}[\s-]?\d{4}\b", re.sub(r"\d{5,}\.\d+", "", html)):
        achados.append("padrão de telefone")
    if re.search(r"\bR\d{3}\b", html):
        achados.append("código id_resp")
    texto_visivel = re.sub(r"<[^>]+>", " ", html)
    for termo in termos_extras:
        termo = str(termo).strip()
        if len(termo) >= 3 and re.search(rf"(?<!\w){re.escape(termo)}(?!\w)", texto_visivel, re.IGNORECASE):
            achados.append("nome de entrevistado ou termo identificador")

    if achados:
        caminho_html.unlink()
        raise ValueError(f"{caminho_html.name} apagado: possível dado pessoal ({', '.join(sorted(set(achados)))}).")
    return True


# ==== Publicação protegida por senha (GitHub Pages) =============================

ARQ_SENHA_PAGES = RAIZ / "Dados" / "senha_pages.txt"
DIR_HTML_ABERTO = DIR_SAIDA / "aberto"  # HTML sem senha: nunca vai para o git nem para docs/
DIR_PAGES = RAIZ / "docs"
STATICRYPT = "staticrypt@3.5.4"
SENHA_MIN_CARACTERES = 12


def ler_senha_pages():
    """Senha do relatório: variável STATICRYPT_PASSWORD ou Dados/senha_pages.txt."""
    import os

    senha = os.environ.get("STATICRYPT_PASSWORD") or (
        ARQ_SENHA_PAGES.read_text(encoding="utf-8").strip() if ARQ_SENHA_PAGES.exists() else ""
    )
    if len(senha) < SENHA_MIN_CARACTERES:
        raise ValueError(
            f"Defina uma senha de pelo menos {SENHA_MIN_CARACTERES} caracteres em {ARQ_SENHA_PAGES} "
            "(ou na variável de ambiente STATICRYPT_PASSWORD). O arquivo cifrado é público e pode ser "
            "atacado offline; senha curta não protege."
        )
    return senha


def _slug(texto):
    import re
    import unicodedata

    ascii_ = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_.lower()).strip("-") or "secao"


CSS_INDICE = """
#barra-paginas { position: sticky; top: 0; z-index: 20; display: flex; gap: 4px; flex-wrap: wrap;
  padding: 8px 16px; background: #fcfcfb; border-bottom: 1px solid #e1e0d9; font: 14px system-ui, sans-serif; }
#barra-paginas a { padding: 4px 10px; border-radius: 6px; color: #52514e; text-decoration: none; }
#barra-paginas a:hover { background: #e1e0d9; color: #0b0b0b; }
#barra-paginas a.atual { background: #2a78d6; color: #ffffff; }
#indice { font: 14px/1.4 system-ui, sans-serif; color: #52514e; padding: 12px 16px; margin: 12px auto;
  max-width: 1100px; border: 1px solid #e1e0d9; border-radius: 8px; background: #fcfcfb; }
#indice strong { display: block; margin-bottom: 6px; color: #0b0b0b; }
#indice ol { list-style: none; margin: 0; padding: 0; }
#indice ol ol { padding-left: 14px; font-size: 13px; }
#indice li { margin: 3px 0; }
#indice a { color: #52514e; text-decoration: none; }
#indice a:hover { color: #2a78d6; text-decoration: underline; }
h2[id], h3[id] { scroll-margin-top: 56px; }
@media (min-width: 1280px) {
  #indice { position: fixed; top: 56px; left: 16px; width: 250px; max-height: calc(100vh - 80px);
    overflow-y: auto; margin: 0; z-index: 10; }
  body > main { padding-left: 290px !important; }
}
"""


def inserir_indice(caminho_html, links=()):
    """Acrescenta ao HTML do nbconvert uma barra com links entre as páginas e um
    índice dos títulos h2/h3 (fixo à esquerda em telas largas, no topo em telas
    estreitas). `links`: pares (texto, href); o par com href "./" é a página atual.
    Os títulos ganham ids ASCII estáveis; o ¶ das âncoras do nbconvert sai."""
    from bs4 import BeautifulSoup

    caminho_html = Path(caminho_html)
    sopa = BeautifulSoup(caminho_html.read_text(encoding="utf-8"), "html.parser")
    for ancora in sopa.select("a.anchor-link"):
        ancora.decompose()

    titulos, usados = [], set()
    for h in sopa.find_all(["h2", "h3"]):
        anterior = h.find_previous_sibling()
        if h.name == "h2" and anterior is not None and anterior.name == "h1":
            continue  # subtítulo logo abaixo do título principal
        texto = h.get_text(" ", strip=True)
        slug, n = _slug(texto), 2
        while slug in usados:
            slug, n = f"{_slug(texto)}-{n}", n + 1
        usados.add(slug)
        h["id"] = slug
        titulos.append((h.name, texto, slug))

    nav = sopa.new_tag("nav", id="indice")
    rotulo = sopa.new_tag("strong")
    rotulo.string = "Índice"
    nav.append(rotulo)
    lista = sopa.new_tag("ol")
    nav.append(lista)
    item_h2 = None
    for nivel, texto, slug in titulos:
        li = sopa.new_tag("li")
        a = sopa.new_tag("a", href=f"#{slug}")
        a.string = texto
        li.append(a)
        if nivel == "h3" and item_h2 is not None:
            sub = item_h2.find("ol")
            if sub is None:
                sub = sopa.new_tag("ol")
                item_h2.append(sub)
            sub.append(li)
        else:
            lista.append(li)
            item_h2 = li

    estilo = sopa.new_tag("style")
    estilo.string = CSS_INDICE
    sopa.head.append(estilo)
    corpo = sopa.body
    corpo.insert(0, nav)
    if links:
        barra = sopa.new_tag("nav", id="barra-paginas")
        for texto, href in links:
            a = sopa.new_tag("a", href=href, **({"class": "atual"} if href == "./" else {}))
            a.string = texto
            barra.append(a)
        corpo.insert(0, barra)
    caminho_html.write_text(str(sopa), encoding="utf-8")
    return [slug for _, _, slug in titulos]


def publicar_relatorio(html_aberto=DIR_HTML_ABERTO / "index.html", destino=DIR_PAGES,
                       titulo="Estudantes trabalhadores em Ciências Sociais (FFLCH-USP)",
                       sentinelas=("Representatividade", "Respostas"), links=(), termos_extras=()):
    """Acrescenta o índice, verifica dados pessoais no HTML aberto e grava em
    `destino` apenas a versão cifrada (StatiCrypt, AES-256). O HTML aberto nunca é
    copiado para `destino`. `sentinelas`: textos da página que não podem aparecer
    no arquivo publicado (prova de que ele saiu cifrado)."""
    import os
    import shutil
    import subprocess

    html_aberto, destino = Path(html_aberto), Path(destino)
    senha = ler_senha_pages()
    inserir_indice(html_aberto, links)
    verificar_sem_dados_pessoais(html_aberto, termos_extras=termos_extras)

    npx = shutil.which("npx")
    if npx is None:
        raise RuntimeError("npx (Node.js) não encontrado; instale o Node para cifrar o relatório.")
    destino.mkdir(exist_ok=True)
    subprocess.run(
        [npx, "--yes", STATICRYPT, str(html_aberto), "-d", str(destino), "--short", "--remember", "30",
         "--template-title", titulo,
         "--template-instructions", "Acesso restrito ao grupo de pesquisa. Digite a senha para ver o relatório.",
         "--template-button", "Entrar", "--template-placeholder", "Senha",
         "--template-error", "Senha incorreta", "--template-remember", "Lembrar neste navegador",
         "--template-color-primary", "#2a78d6", "--template-color-secondary", "#fcfcfb"],
        check=True, cwd=RAIZ, env={**os.environ, "STATICRYPT_PASSWORD": senha},
    )

    cifrado = (destino / html_aberto.name).read_text(encoding="utf-8")
    if any(t in cifrado for t in sentinelas):
        (destino / html_aberto.name).unlink()
        raise RuntimeError("Arquivo publicado contém texto do relatório sem cifrar; removido.")
    return destino / html_aberto.name
