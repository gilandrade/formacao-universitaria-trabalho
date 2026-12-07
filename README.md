# Estudantes trabalhadores em Ciências Sociais (FFLCH-USP)

Análise do questionário de triagem do projeto *Trabalho remunerado, vida cotidiana e sentidos da formação universitária: um estudo com estudantes de Ciências Sociais da FFLCH-USP* (FSL0203 · Métodos e Técnicas de Pesquisa I).

O questionário tem dois usos: (1) descrever a amostra de estudantes trabalhadores e (2) selecionar no mínimo 5 entrevistados por grupo — quem trabalha **para se sustentar** e quem trabalha **por outros motivos** — para as entrevistas narrativas biográficas.

**Páginas** (GitHub Pages, protegidas por senha, sem dados pessoais):

- `docs/index.html`: relatório do questionário (achados, critérios, funil de seleção e representatividade);
- `docs/topicos/index.html`: tópicos (LDA) e dicionário de conceitos das entrevistas, com as entrevistas pseudonimizadas.

## Estrutura

```
├── referencias/          projeto de pesquisa e Anuário USP 2025 (Tab. 2.01)
├── Dados/                NÃO versionado: respostas brutas e listas de contato
│   ├── respostas_formulario.csv
│   ├── transcricoes/     transcrições das entrevistas (ver Modelagem de tópicos)
│   └── saida/            base limpa, listas de selecionados e saida/topicos/
├── src/utils.py          leitura, limpeza, classificação, critérios e seleção
├── src/topicos.py        transcrições: segmentação, pré-processamento, LDA e prevalência
├── src/conceitos.py      dicionário de conceitos: marcação e medidas por segmento
├── dicionarios/          listas de conceitos (conceitos_teste.csv: lista-teste)
├── notebooks/
│   ├── 01_limpeza.ipynb
│   ├── 02_descritivas.ipynb
│   ├── 03_selecao_entrevistados.ipynb
│   ├── 04_relatorio.ipynb   gera docs/index.html
│   ├── 05_topicos.ipynb     modelagem de tópicos das entrevistas
│   ├── 06_conceitos.ipynb   dicionário de conceitos (roda depois do 05)
│   └── 07_relatorio_topicos.ipynb   gera docs/topicos/index.html (roda depois do 05)
└── docs/
    ├── index.html        relatório do questionário
    └── topicos/index.html  tópicos e conceitos das entrevistas
```

## Critérios

**Grupos** (dependência da renda + motivo declarado):

| Dependência da renda do trabalho | Grupo |
|---|---|
| Integral ou bastante | `sustento` |
| Pouca ou nenhuma | `outros` |
| Parcial | pelo motivo: garantir o próprio sustento / contribuir com a família → `sustento`; demais → `outros` |

Casos em que dependência e motivo divergem são marcados `revisar`.

**Duplicadas:** se o mesmo e-mail aparece em mais de uma resposta, fica só a mais recente (a anterior é descartada). Respostas sem e-mail não podem ser cruzadas.

**Elegibilidade para entrevista:** exerce atividade remunerada · até 25 anos · turno noturno · 3º ao 8º semestre · aceitou a entrevista e informou e-mail.

O recorte segue o projeto (só noturno); o vespertino foi testado como alternativa, mas não é usado. A tabela de sensibilidade em `03_selecao_entrevistados` mostra o efeito de cada critério sobre o tamanho dos grupos (os números mudam a cada atualização das respostas).

**Seleção:** dentro de cada grupo, as ordens 1 e 2 são o par mais diferente entre si (distância de Gower ponderada sobre vínculo, motivo, área, dependência, turno, semestre, idade e deslocamentos); as seguintes entram por *farthest-first* (maior distância ao mais próximo dos já escolhidos), preferindo casos sem `revisar`. Pesos em `PESOS_DISTANCIA`. Os 5 primeiros são titulares; os demais, reservas na ordem de contato.

Os critérios são constantes no topo de `src/utils.py` (`IDADE_MAX`, `TURNOS_ELEGIVEIS`, `SEMESTRE_MIN`, `SEMESTRE_MAX`, `MIN_POR_GRUPO`).

## Como reproduzir

1. Baixe as respostas: na planilha do Forms, **Arquivo → Fazer download → Valores separados por vírgula (.csv)** e salve como `Dados/respostas_formulario.csv`.
2. Crie o ambiente e rode os notebooks:

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows; no Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

jupyter nbconvert --to notebook --execute --inplace notebooks/01_limpeza.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_descritivas.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_selecao_entrevistados.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_relatorio.ipynb   # também publica docs/index.html (ver abaixo)
```

A lista com contatos dos selecionados fica em `Dados/saida/selecao_entrevistados.csv`.

## Modelagem de tópicos das entrevistas

`05_topicos.ipynb` mostra quais temas aparecem nas entrevistas narrativas, em que ordem e onde faltam. O modelo é um LDA, seguindo a lógica da *computational grounded theory* (Nelson, 2020):

1. o LDA detecta padrões de palavras que coocorrem;
2. lemos os trechos mais típicos de cada tópico para validá-lo e nomeá-lo;
3. comparamos os tópicos entre relato principal e aprofundamento, entre entrevistas e entre os grupos `sustento` e `outros`.

**Papel no projeto.** A análise das entrevistas é a reconstrução biográfica de caso (Rosenthal, 2014), que lê cada narrativa em sequência. O LDA recorta e reagrupa o texto, então entra só como **análise prévia**: dá um panorama do material e ajuda a escolher casos e trechos para a leitura detalhada (Rosenthal, 2014, p. 255-256). Seus tópicos são descritivos; os temas interpretativos são construídos pelo grupo (M. Campos, 2024, p. 61-63).

### Arquivos de entrada

Ficam em `Dados/transcricoes/`, fora do git:

| Arquivo | Conteúdo |
|---|---|
| `R069 - outros.txt`, `R001 - outros/Parte 1.txt`… | Transcrição em um de dois formatos, detectados pelo conteúdo: faster-whisper (`[hh:mm:ss] texto`) ou Tactiq (`mm:ss Nome: fala`, com o horário de início no cabeçalho). Nomeie como `R(código) - grupo`, com o `id_resp` do respondente na seleção (`Dados/saida/selecao_entrevistados.csv`) e o grupo (`outros` ou `sustento`). |
| `entrevistas.csv` | Colunas `id_entrevista,arquivo,grupo,inicio,fim,entrevistado`. `id_entrevista` segue o nome do arquivo (`R069 - outros`). Entrevista em várias partes: liste os arquivos em `arquivo` separados por `\|`, na ordem (ex.: `R001 - outros/Parte 1.txt\|R001 - outros/Parte 2.txt`). As partes do Tactiq entram numa linha do tempo única pelo horário de cada reunião, e `inicio`/`fim` usam essa linha do tempo. `entrevistado` é o nome como aparece na transcrição; só é preciso no Tactiq. `grupo` é `sustento` ou `outros`. `inicio` (`hh:mm:ss`) é o começo da **resposta à pergunta inicial**: corta o termo de consentimento e a própria pergunta. `fim` corta a despedida. |
| `termos_identificadores.txt` | Nomes de pessoas, empresas, escolas e cidades citados, um por linha. Saem do vocabulário e viram `[...]` nos trechos exportados. |

**Fala do entrevistador:** no Tactiq, toda fala de quem não é o `entrevistado` conta como do entrevistador, inclusive a mensagem automática da extensão. No Whisper, a transcrição não separa quem fala: antes de rodar, comece com `E:` cada linha do entrevistador (ex.: `E: [00:09:31] Muito legal...`). Essas linhas são descartadas e marcam a fronteira entre respostas. A primeira resposta (depois de `inicio`) é o **relato principal**; as demais, a fase de **aprofundamento**.

### Pipeline (`src/topicos.py`)

1. **Leitura:** corta por `inicio`/`fim` e junta repetições consecutivas da mesma frase (alucinação do Whisper).
2. **Segmentação:** a fala do entrevistado vira segmentos de ~150 palavras (~1 min), sem atravessar uma pergunta. Cada segmento é um documento do modelo e leva a fase (`relato principal` ou `aprofundamento`).
3. **Pré-processamento:** turnos longos do Tactiq são quebrados em frases, com o tempo interpolado. Ficam substantivos, verbos e adjetivos. A classe gramatical vem do spaCy `pt_core_news_md`; os lemas dos verbos vêm do simplemma, porque o spaCy erra a 1ª pessoa do pretérito ("estudei", "fiquei"). Saem stopwords, marcadores orais ("tipo", "assim", "né"…), genéricos que aparecem por igual em todas as entrevistas ("sentir", "pessoa", "entrar", "sair"), meses e termos identificadores.
4. **Vocabulário:** só termos presentes em pelo menos 2 segmentos e em no máximo 50% deles.
5. **Escolha de k:** compara coerência NPMI, estabilidade (o quanto as palavras-chave de cada tópico se repetem ao refazer o LDA com outras 10 sementes), perplexidade e nº de tópicos isolados para k de 3 a 8. A escolha final é pela leitura dos tópicos (`K_FINAL` no notebook).
6. **Rótulos:** em `ROTULOS_TOPICOS`, cada rótulo é indexado pelas 3 primeiras palavras-chave do tópico, não pelo número. Assim ele não troca de tópico quando o modelo é refeito com novas entrevistas. O notebook também gera `livro_de_topicos_modelo.csv` (definição, o que não é, tema), no formato do livro de códigos de M. Campos (2024).
7. **Resultados:**
   - % da fala de cada tópico por entrevista e na média das entrevistas, em que cada entrevistado pesa igual;
   - relato principal x aprofundamento: o que o entrevistado trouxe por conta própria e o que veio do roteiro;
   - ausências por entrevista e tópicos isolados;
   - comparação entre os grupos `sustento` e `outros`;
   - sequência dos tópicos ao longo da entrevista;
   - coocorrência de tópicos nos mesmos segmentos (densidade);
   - pares de entrevistas com perfis mais parecidos e mais diferentes, para contraste mínimo e máximo.

Os parâmetros são constantes no topo de `src/topicos.py`. As saídas (CSVs e PNGs) ficam em `Dados/saida/topicos/`. Os trechos representativos, que contêm falas, só existem lá e nunca aparecem no notebook.

**Instalação:** o modelo do spaCy está em `requirements.txt`. Se não instalar, rode `python -m spacy download pt_core_news_md`.

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/05_topicos.ipynb
```

### Referências do método

- Blei, Ng & Jordan (2003), LDA.
- Nelson (2020), "Computational grounded theory", *Sociological Methods & Research*.
- Moreli (2021), "A tirania do acesso à informação", em *Inteligência Artificial: avanços e tendências* (IEA-USP). Defende o LDA como exercício híbrido, quantitativo e interpretativo.
- Campos, Santos, Juruá & Candido (2023), *Cadernos de Pesquisa*. Usam modelagem de tópicos nas teses de sociologia brasileiras.
- Caseli & Nunes (org.), *Processamento de Linguagem Natural* (BPLN), cap. 4 e 10.
- Rosenthal (2014), *Pesquisa social interpretativa*:
  - cap. 7: limites da codificação e seu uso como análise prévia;
  - 3.2.4: contraste mínimo e máximo;
  - 5.4.3 e 6.2.3: relato principal e campo temático;
  - p. 261: atenção às ausências.
- M. Campos (2024), *Análise de dados qualitativos*, cap. 3 e 4:
  - tópicos x temas;
  - frequência que reflete o roteiro;
  - densidade;
  - número de categorias;
  - livro de códigos.
- Laperrière (2008), "A teorização enraizada": incidentes com vários conceitos, comparação contínua, saturação.
- Torres-Freire (2021), "Tecnologia, dados e novas possibilidades para a pesquisa social": dados produzidos x encontrados, transparência dos modelos, anonimização.

## Dicionário de conceitos das entrevistas

`06_conceitos.ipynb` complementa o LDA pelo caminho inverso. O grupo define os conceitos do projeto e as palavras que indicam cada um, e o notebook marca em quais segmentos cada conceito aparece. O LDA é indutivo (o algoritmo agrupa as palavras); o dicionário é dedutivo (procura o que o projeto espera). É o passo de confirmação de Nelson (2020) e equivale a uma lista de códigos prévia (M. Campos, 2024).

**Lista.** `dicionarios/conceitos_teste.csv` é uma lista-teste com 10 conceitos tirados do projeto de pesquisa: trabalho, sustento, tempo e rotina, cansaço, sociabilidade, pertencimento, atividades extracurriculares, estudo e desempenho, formação e futuro, realização.

- **Formato:** uma linha por conceito, com as colunas `conceito,rotulo,definicao,fonte_no_projeto,termos`. Os `termos` são palavras únicas na forma de dicionário (infinitivo, singular), separadas por espaço.
- **Como casa:** uma palavra do texto conta se a forma escrita ou o lema for igual ao termo ("amigas" conta como "amiga", "estudei" como "estudar").
- **Para usar a lista do grupo:** copie para `dicionarios/conceitos.csv`, edite e troque `ARQ_DICIONARIO` em `src/conceitos.py`.

**Resultados:**

- termos encontrados por conceito, para achar palavras ambíguas;
- % dos segmentos que mencionam cada conceito e ocorrências por mil palavras;
- relato principal x aprofundamento, sustento x outros, por entrevista;
- cruzamento conceito x tópico do LDA, que ajuda a nomear os tópicos.

Saídas em `Dados/saida/conceitos/`. Os trechos marcados, que contêm falas, só existem lá.

**Ordem:** o 06 lê os segmentos exportados pelo 05 (`Dados/saida/topicos/segmentos_topicos.csv`), então rode o 05 primeiro.

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/05_topicos.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/06_conceitos.ipynb
```

**Limitações:**

- Mede de que se fala, não o que se diz: falar de "dinheiro" não diz se a pessoa precisa dele.
- Não entende negação nem ironia.
- O resultado depende das palavras escolhidas. Compare cada conceito entre entrevistas, fases e grupos, não um conceito com outro.

## Privacidade

As respostas contêm e-mails e telefones, e as transcrições contêm a fala e os nomes dos entrevistados. Por isso:

- `Dados/` está no `.gitignore`;
- os notebooks não exibem linhas individuais com contato nem falas;
- o relatório traz apenas agregados;
- `05_topicos.ipynb` confere que nenhum termo de `termos_identificadores.txt` chega ao vocabulário do modelo.

## Publicação no GitHub Pages (protegida por senha)

O repositório é privado, mas o GitHub Pages é público. Por isso `docs/index.html` **nunca contém o relatório aberto**: é uma página com campo de senha, que decifra o conteúdo no navegador (StatiCrypt, AES-256).

Ao rodar `04_relatorio.ipynb` (salve o notebook antes):

1. o relatório aberto é gravado em `Dados/saida/aberto/index.html` (fora do git);
2. `verificar_sem_dados_pessoais()` confere o HTML contra os e-mails e telefones reais do CSV, padrões genéricos de e-mail e telefone e os códigos `R001…` dos respondentes. Se achar qualquer um, apaga o arquivo e o notebook dá erro;
3. só a versão cifrada é gravada em `docs/index.html`.

**Senha:** fica em `Dados/senha_pages.txt` (git-ignorado) ou na variável de ambiente `STATICRYPT_PASSWORD`, com no mínimo 12 caracteres. O arquivo cifrado é público e pode ser atacado offline sem limite de tentativas, então use uma senha longa (ex.: frase de 4 a 5 palavras). Trocar a senha não invalida cópias já baixadas. Requer Node.js (`npx`).

`.staticrypt.json` guarda apenas o sal (não é segredo) e é versionado, para o "lembrar neste navegador" continuar valendo entre atualizações.

Para ativar: Settings → Pages → Branch `main`, pasta `/docs`.

### Página de tópicos e conceitos

`07_relatorio_topicos.ipynb` gera `docs/topicos/index.html` (endereço `.../topicos/`) pelo mesmo caminho: HTML aberto em `Dados/saida/aberto/topicos/`, verificação e só a versão cifrada em `docs/topicos/`. Ele lê as saídas do 05 e refaz o dicionário de conceitos, então rode o 05 antes:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/05_topicos.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/07_relatorio_topicos.ipynb
```

- **Pseudônimos:** o `id_entrevista` contém o código do respondente, então as entrevistas viram `E1 (outros)`, `E2 (sustento)`… na ordem de `entrevistas.csv`, antes de montar tabelas e gráficos (a verificação não lê o texto dentro das imagens).
- **Verificação extra:** além de e-mails, telefones e códigos `R001…`, a página não pode conter os ids originais, os nomes dos entrevistados nem os termos de `termos_identificadores.txt`.
- **Sem falas:** a coluna `texto` sai logo depois da marcação dos conceitos.

**Índice e navegação.** As duas páginas ganham um índice das seções (fixo à esquerda em telas largas) e uma barra com links entre elas (`inserir_indice()` em `src/utils.py`). Com a mesma senha e o mesmo sal, "lembrar neste navegador" vale para as duas.
