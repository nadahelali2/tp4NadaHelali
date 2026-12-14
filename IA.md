# Utilisation de l'IA - TP4 Web

## 1. Intégration des PDF chargés dans le RAG

### Problème rencontré

Le professeur fournit le code du formulaire d'upload ainsi que
la classe MagasinEmbeddings. Cependant, je ne savais pas comment
intégrer les documents chargés dans le système de routage déjà
mis en place, sans perdre l'historique de la conversation.

### Pourquoi j'ai utilisé l'IA

Les ressources du cours expliquent les différents composants
séparément, mais je n'ai pas trouvé de solution complète pour
ajouter dynamiquement une nouvelle source documentaire à mon
application tout en conservant les fonctionnalités précédentes.

### Prompt utilisé

J'ai fourni à ChatGPT le code du professeur pour l'upload,
ainsi que mes classes et ma page JSF, afin de m'aider à
intégrer cette fonctionnalité dans mon application existante.

### Réponse obtenue

L'IA m'a proposé d'ajouter un nouveau ContentRetriever associé
au magasin d'embeddings des fichiers chargés, puis de reconstruire
l'assistant après le premier chargement en conservant la même
mémoire conversationnelle.

### Ce que j'ai appris

J'ai compris comment ajouter une nouvelle source documentaire
dans un système RAG existant et comment reconstruire le routeur
sans réinitialiser la mémoire de la conversation.

J'ai également vérifié le fonctionnement en chargeant le fichier
langchain4j.pdf. Les logs ont confirmé l'ajout de 183 segments
dans le magasin d'embeddings et le routage vers le document chargé.