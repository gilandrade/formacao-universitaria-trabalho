# Estudantes trabalhadores em Ciências Sociais (FFLCH-USP)

Análise do questionário de triagem do projeto *Trabalho remunerado, vida cotidiana e sentidos da formação universitária: um estudo com estudantes de Ciências Sociais da FFLCH-USP* (FSL0203 · Métodos e Técnicas de Pesquisa I).

O questionário tem dois usos: (1) descrever a amostra de estudantes trabalhadores e (2) selecionar no mínimo 5 entrevistados por grupo — quem trabalha **para se sustentar** e quem trabalha **por outros motivos** — para as entrevistas narrativas biográficas.

**Relatório:** `docs/index.html` (achados, critérios, funil de seleção e representatividade; sem dados pessoais). Publicado no GitHub Pages protegido por senha.

## Estrutura

```
├── referencias/          projeto de pesquisa e Anuário USP 2025 (Tab. 2.01)
├── Dados/                NÃO versionado: respostas brutas e listas de contato
│   ├── respostas_formulario.csv
│   └── saida/            base limpa e listas de selecionados
├── src/utils.py          leitura, limpeza, classificação, critérios e seleção
├── notebooks/
│   ├── 01_limpeza.ipynb
│   ├── 02_descritivas.ipynb
│   ├── 03_selecao_entrevistados.ipynb
│   └── 04_relatorio.ipynb   gera docs/index.html
└── docs/index.html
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

**Elegibilidade para entrevista:** exerce atividade remunerada · até 25 anos · turno noturno **ou vespertino** · 3º ao 8º semestre · aceitou a entrevista e informou e-mail.

O projeto previa apenas o noturno. O grupo decidiu incluir o vespertino para ter margem de reservas no grupo `outros`. A tabela de sensibilidade em `03_selecao_entrevistados` mostra o efeito de cada critério sobre o tamanho dos grupos (os números mudam a cada atualização das respostas).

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

## Privacidade

As respostas contêm e-mails e telefones. Por isso `Dados/` está no `.gitignore`, os notebooks não exibem linhas individuais com contato e o relatório traz apenas agregados.

## Publicação no GitHub Pages (protegida por senha)

O repositório é privado, mas o GitHub Pages é público. Por isso `docs/index.html` **nunca contém o relatório aberto**: é uma página com campo de senha, que decifra o conteúdo no navegador (StatiCrypt, AES-256).

Ao rodar `04_relatorio.ipynb` (salve o notebook antes):

1. o relatório aberto é gravado em `Dados/saida/aberto/index.html` (fora do git);
2. `verificar_sem_dados_pessoais()` confere o HTML contra os e-mails e telefones reais do CSV, padrões genéricos de e-mail e telefone e os códigos `R001…` dos respondentes. Se achar qualquer um, apaga o arquivo e o notebook dá erro;
3. só a versão cifrada é gravada em `docs/index.html`.

**Senha:** fica em `Dados/senha_pages.txt` (git-ignorado) ou na variável de ambiente `STATICRYPT_PASSWORD`, com no mínimo 12 caracteres. O arquivo cifrado é público e pode ser atacado offline sem limite de tentativas, então use uma senha longa (ex.: frase de 4 a 5 palavras). Trocar a senha não invalida cópias já baixadas. Requer Node.js (`npx`).

`.staticrypt.json` guarda apenas o sal (não é segredo) e é versionado, para o "lembrar neste navegador" continuar valendo entre atualizações.

Para ativar: Settings → Pages → Branch `main`, pasta `/docs`.
