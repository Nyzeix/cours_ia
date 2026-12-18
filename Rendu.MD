## Auteur: Soubigou Nicolas - M2 LDFS

# 03. Agent IA

## 3.1 RAG

### 3.1.1. Premier rag

#### 2. 
Rôle:
- .env
Permet de définir les clés OpenIA API, et le modèle utilisé.
- pyproject.toml
L'ensemble des dépendances du projet.
- uv.lock
Défini les paramètres / dépendances de Jupyter.

#### 4. Charger et explorer le dataset

Aucune "answer" n'est retournée vide. Ça ne veut pas dire que toutes les réponses sont correctes.

#### 5. Construire la search

Changer la formulation, ou la langue modifie légèrement les résultats obtenus. La fiche voulue apparait toujours, mais pas dans la même position.

Les résultats: 
```
Rank: 3 : ia-023 : Qu’est-ce qu’un agent dans le parcours du dépôt ia ?
Rank: 4 : ia-025 : Quels composants sont construits pour réaliser l’agent ?
```
ne sont pas utiles et ne répondent pas à la question initiale.


#### 6. Construire le prompt

Avant toutes choses, selon Claude, voici la manière d'écrire un prompt:

1. Setting the stage: What is your role and what are your objectives? Is there context about your work that Claude should know about?
2. Defining the task: What action do you want Claude to take? Do you want Claude to write, analyze, build, or something else?
3. Specifying rules: What's the style or tone you want Claude to use? Are there examples that you can attach to show Claude what you're looking for?

Référence: [Claude Course 1 : Introduction to Project](https://academy.claude.com/courses/claude-101/introduction-to-projects)

Avec un prompt vide: `build_prompt(question, [])`, l'agent ne répond rien.

#### 7. Assembler la pipeline RAG

La réponse du modèle a évolué, dans le bon sens, sa réponse:
```
Si vous réalisez le projet en groupe, **une appréciation est donnée à chaque étudiant individuellement**. Les documents indiquent donc une **évaluation individuelle**, même pour un travail de groupe.

Documents sources :
- **ia-019** : https://github.com/elomedah/repo-metadata/blob/main/knowledge_base.json


ia-019 https://github.com/elomedah/repo-metadata/blob/main/knowledge_base.json
ia-016 https://github.com/elomedah/ia/blob/main/projet/README.md
ia-018 https://github.com/elomedah/ia/blob/main/projet/README.md
ia-026 https://github.com/elomedah/ia/blob/main/03-agent-ia/3.2-agents/3.2.3-function-calling.md
```

Sa réponse est devenu contextualisé par rapport au sujet.

`load_faq_data` permet le chargement des données du documents "knownledges_base.json"
`build_index`  fait l'entrainement sur les documents chargés.
`search` fait la recherche des informations dans les fichiers, en prenant la question en entrée.
`build_prompt` construit le prompt complet fourni en entrée du rag pour la recherche.
`llm` retounre le model.
`rag`créé le rag complet.


### 3.1.2 Créer un RAG helper

J'ai pas compris la question.

### 3.1.3 Séparation data ingestion et interrogation

La base documentaire est statique entre les questions, un seul appel suffit. 

Les deux moteurs de recherche possèdent une interface similaire permettant de les interchanger sans modifier le fonctionnement de l'assistant. Cependant, ils utilisent des algorithmes de classement différents, donc pour une même question, les deux algorithmes peuvent proposer des sorties (réponses) différentes:

| Position | `minsearch` | `sqlitesearch` |
|---|---------|-------|
| 1 |  ia-002 : Modules du parcours IA |  ia-002 : Modules du parcours IA |
| 2 |  ia-020 : Les trois parcours Agents IA |  ia-020 : Les trois parcours Agents IA |
| 3 |  ia-023 : Définition d'un agent |  ia-003 : Prérequis des TP |
| 4 |  ia-025 : Composants d'un agent |  ia-001 : Rôle du dépôt |

Ici, les réponses des rangs 3 et 4 diffèrent.


## 3.2 Agents

### 3.2.2 Rag Revision

On s'aperçoit que la recherche avec une faute de frappe (MLflwo au lieu de MLflow), et en anglais ("experiment ttracking") fait que la réponse est vide, rien n'est trouvé.

### 3.2.3 Function calling

Le traitement apporté au texte en entrée permet une reformulation (selon les données du LLM) de l'entrée, permettant une compréhension et une meilleure recherche dans les documents. La réponse du modèle devient aussi plus concise et sûre.

### 3.2.4 Agentic Loop

J'ai posé la même question au RAG et à l'agent en gardant la faute de frappe dans « Où apprendre MLflwo et le déploiement avec Docker ? ».

| | Recherches | Tokens en entrée | Tokens en sortie |
|---|---|---|---|
| RAG | 1 | 607 | 201 |
| Agent | 1 | 1134 | 205 |

Avec la question complète, le RAG retrouve les deux bonnes fiches malgré la faute de frappe.
On s'aperçoit que l'agent a corrigé « MLflwo » en « MLflow » dans sa recherche.
Les deux premières fiches sont les mêmes, seul l'ordre change. Les deux autres ne répondent pas à la question.

Les deux réponses s'appuient bien sur la fiche ia-013 pour le suivi des expériences avec MLflow et sur la fiche ia-015 pour le déploiement avec Docker.
Ici, l'agent a consommé plus de tokens pour arriver au même résultat.

J'ai ensuite demandé dans quel cours on pouvait apprendre à faire une pâte à crêpes.
Après 3 recherches, l'agent m'indique qu'il n'a trouvé aucun cours sur le sujet.

En reprenant la première question avec `max_iterations=1`, l'agent trouve les deux fiches, mais la boucle s'arrête juste après la recherche (`iteration_limit`). Un deuxième apple permet au modèle de me répondre.

### 3.2.6 Les frameworks

Avec PydanticAI, j'ai gardé la fonction de recherche et le même index que pour le RAG.
Dans le 3.2.4, je devais gérer moi-même les échanges entre le modèle et la fonction search. Ici, une fois la fonction déclarée avec `@pydantic_assistant.tool`, c'est `run` qui s'en charge.

J'ai posé les mêmes questions aux deux dans [agents-pydantic.ipynb](agents-pydantic.ipynb).

| Question | Méthode | Fiches retrouvées | Liens cités | Appels au LLM | Tokens en entrée | Tokens en sortie |
|---|---|---|---|---|---|---|
| MLflow | RAG | ia-013, ia-011 | [Lien 1](https://github.com/elomedah/ia/blob/main/04-mlops/02-track-experiences/README.md), [Lien 2](https://github.com/elomedah/ia/blob/main/04-mlops/README.md) | 1 | 340 | 155 |
| MLflow | Agent | ia-013, ia-011 | [Lien 1](https://github.com/elomedah/ia/blob/main/04-mlops/02-track-experiences/README.md), [Lien 2](https://github.com/elomedah/ia/blob/main/04-mlops/README.md) | 2 | 506 | 193 |
| MLflwo | RAG | Aucune | Aucun | 0 | 0 | 0 |
| MLflwo | Agent | ia-013, ia-023, ia-001, ia-020 | [Lien 1](https://github.com/elomedah/ia/blob/main/04-mlops/02-track-experiences/README.md) | 2 | 707 | 174 |
| Experiment tracking | RAG | Aucune | Aucun | 0 | 0 | 0 |
| Experiment tracking | Agent | ia-013, ia-027, ia-034, ia-030 | [Lien 1](https://github.com/elomedah/ia/blob/main/04-mlops/02-track-experiences/README.md) | 3 | 967 | 194 |
| MLflow et Docker | RAG | ia-013, ia-015, ia-011, ia-026 | [Lien 2](https://github.com/elomedah/ia/blob/main/04-mlops/README.md), [Lien 1](https://github.com/elomedah/ia/blob/main/04-mlops/02-track-experiences/README.md) | 1 | 587 | 382 |
| MLflow et Docker | Agent | ia-013, ia-015, ia-011, ia-002, ia-016 | [Lien 1](https://github.com/elomedah/ia/blob/main/04-mlops/02-track-experiences/README.md), [Lien 2](https://github.com/elomedah/ia/blob/main/04-mlops/README.md) | 2 | 1320 | 284 |
| Pâte à crêpes | RAG | ia-021, ia-015, ia-001, ia-027 | [Lien 3](https://github.com/elomedah/ia/blob/main/README.md), [Lien 4](https://github.com/elomedah/ia/blob/main/03-agent-ia/3.1-rag/README.md), [Lien 2](https://github.com/elomedah/ia/blob/main/04-mlops/README.md), [Lien 5](https://github.com/elomedah/ia/blob/main/03-agent-ia/3.2-agents/3.2.3-function-calling.md) | 1 | 631 | 201 |
| Pâte à crêpes | Agent | ia-001, ia-033, ia-031, ia-023 | [Lien 3](https://github.com/elomedah/ia/blob/main/README.md), [Lien 6](https://github.com/elomedah/ia/blob/main/03-agent-ia/3.3-vector/README.md), [Lien 7](https://github.com/elomedah/ia/blob/main/03-agent-ia/3.2-agents/3.2.1-agents-intro.md) | 2 | 773 | 274 |

Pour « Où apprendre MLflow ? », les deux retrouvent les mêmes fiches et donnent les mêmes liens. Le RAG répond en un seul appel au modèle, contre deux pour l'agent.

J'ai ensuite inversé deux lettres dans MLflow. Cette fois-ci, contrairement au 3.2.4, j'ai enlevé la partie sur Docker.
Le RAG ne retrouve aucune fiche. Il n'appelle donc pas le modèle, ce qui explique les 0 tokens.
On retrouve le même problème avec la question en anglais. Dans les deux cas, l'agent retrouve la fiche ia-013 et donne le lien vers le cours sur le suivi des expériences.

Pour MLflow et Docker, les deux réponses renvoient vers les bons cours (ia-013 et ia-015). L'agent retrouve une fiche de plus, mais au final, les deux donnent les mêmes liens.

Pour la pâte à crêpes, les deux retrouvent des fiches et citent des liens. Aucun des liens ne donne de recette. On peut donc avoir des résultats sans qu'ils soient utiles pour répondre à la question.

Ici, je garderais le RAG pour les questions simples. Si la recherche ne donne rien, je tenterais une reformulation avant de relancer la recherche. C'est surtout pour la faute de frappe et la question en anglais que l'agent m'a été utile.
