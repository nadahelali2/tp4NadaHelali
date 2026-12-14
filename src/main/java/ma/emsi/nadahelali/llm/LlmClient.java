package ma.emsi.nadahelali.llm;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentParser;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.loader.ClassPathDocumentLoader;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.message.SystemMessage;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.memory.ChatMemory;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.model.google.genai.GoogleGenAiChatModel;
import dev.langchain4j.model.output.Response;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.rag.content.retriever.WebSearchContentRetriever;
import dev.langchain4j.rag.query.Query;
import dev.langchain4j.rag.query.router.LanguageModelQueryRouter;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.rag.query.transformer.CompressingQueryTransformer;
import dev.langchain4j.rag.query.transformer.QueryTransformer;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.tavily.TavilyWebSearchEngine;

import jakarta.annotation.PostConstruct;
import jakarta.enterprise.context.Dependent;
import jakarta.inject.Inject;

import java.io.Serializable;
import java.util.Collection;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

@Dependent
public class LlmClient implements Serializable {

    private String systemRole;

    private Assistant assistant;

    private ChatMemory chatMemory;

    private ChatModel model;

    private Map<ContentRetriever, String> descriptions;

    private ContentRetriever retrieverDocumentsLocaux;

    private boolean documentsLocauxDisponibles = false;

    @Inject
    private MagasinEmbeddings magasinEmbeddings;

    public LlmClient() {
    }

    @PostConstruct
    public void initialiser() {

        String cle = System.getenv("GEMINI_KEY");

        this.model = GoogleGenAiChatModel.builder()
                .apiKey(cle)
                .modelName("gemini-3.5-flash-lite")
                .logRequests(true)
                .logResponses(true)
                .build();

        EmbeddingModel embeddingModel =
                new AllMiniLmL6V2EmbeddingModel();

        // Test 3 : deux magasins d'embeddings distincts

        ContentRetriever retrieverRag =
                creerContentRetriever("rag.pdf", embeddingModel);

        ContentRetriever retrieverTourisme =
                creerContentRetriever("tourisme-maroc.pdf", embeddingModel);

        // Test 5 : recherche Web avec Tavily

        WebSearchEngine webSearchEngine =
                TavilyWebSearchEngine.builder()
                        .apiKey(System.getenv("TAVILY_KEY"))
                        .build();

        ContentRetriever webContentRetriever =
                WebSearchContentRetriever.builder()
                        .webSearchEngine(webSearchEngine)
                        .maxResults(3)
                        .build();

        // Optionnel : documents PDF charges par l'utilisateur

        this.retrieverDocumentsLocaux =
                EmbeddingStoreContentRetriever.builder()
                        .embeddingStore(
                                magasinEmbeddings.getEmbeddingStore())
                        .embeddingModel(
                                magasinEmbeddings.getEmbeddingModel())
                        .maxResults(4)
                        .minScore(0.5)
                        .build();

        this.descriptions = new LinkedHashMap<>();

        descriptions.put(
                retrieverRag,
                "Document sur l'intelligence artificielle, "
                        + "les LLM, le fine-tuning, le RAG "
                        + "et le prompt engineering.");

        descriptions.put(
                retrieverTourisme,
                "Document sur le tourisme au Maroc, "
                        + "les villes touristiques, les monuments "
                        + "et la gastronomie marocaine.");

        descriptions.put(
                webContentRetriever,
                "Recherche sur Internet pour les actualites, "
                        + "les informations recentes, les evenements "
                        + "et les questions factuelles non couvertes "
                        + "par les documents PDF.");

        this.chatMemory =
                MessageWindowChatMemory.withMaxMessages(20);

        construireAssistant();
    }

    /**
     * Activation des documents charges par l'utilisateur.
     */
    public void activerDocumentsLocaux() {

        if (!documentsLocauxDisponibles) {

            documentsLocauxDisponibles = true;

            descriptions.put(
                    retrieverDocumentsLocaux,
                    "Documents PDF locaux charges par l'utilisateur. "
                            + "Utiliser cette source pour les questions "
                            + "sur les fichiers ajoutes, leurs contenus, "
                            + "leurs resumes et les QCM associes.");

            construireAssistant();

            System.out.println(
                    "Upload PDF - Source documentaire locale activee");
        }
    }

    /**
     * Construction de l'assistant et du routeur.
     */
    private void construireAssistant() {

        // Test 3 et Test 5 : routage des sources

        QueryRouter routeurSources =
                new LanguageModelQueryRouter(model, descriptions);

        // Test 4 : eviter les recherches inutiles

        QueryRouter queryRouter =
                new MonQueryRouter(
                        model,
                        routeurSources,
                        documentsLocauxDisponibles,
                        retrieverDocumentsLocaux);

        // Test 2 : transformation de la question

        QueryTransformer compressingTransformer =
                CompressingQueryTransformer.builder()
                        .chatModel(model)
                        .build();

        QueryTransformer queryTransformer = query -> {

            if (estSalutation(query.text())
                    || concerneDocumentLocal(query.text())) {

                return Collections.singletonList(query);
            }

            return compressingTransformer.transform(query);
        };

        RetrievalAugmentor retrievalAugmentor =
                DefaultRetrievalAugmentor.builder()
                        .queryTransformer(queryTransformer)
                        .queryRouter(queryRouter)
                        .build();

        this.assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(chatMemory)
                .retrievalAugmentor(retrievalAugmentor)
                .build();
    }

    private static boolean estSalutation(String texte) {

        String question = texte.toLowerCase(Locale.ROOT)
                .replaceAll("[\\p{Punct}]+", "")
                .trim();

        return question.matches(
                "bonjour|bonsoir|salut|hello|hi|merci|au revoir"
        );
    }

    /**
     * Identification des demandes explicites
     * concernant un document local.
     */
    private static boolean concerneDocumentLocal(String texte) {

        String question = texte.toLowerCase(Locale.ROOT);

        return question.contains("pdf chargé")
                || question.contains("pdf ajouté")
                || question.contains("document chargé")
                || question.contains("document ajouté")
                || question.contains("fichier chargé")
                || question.contains("fichier ajouté")
                || question.contains("document local")
                || question.contains("fichier local")
                || question.contains("pdf local");
    }

    // Test 4 : routeur personnalise

    private static class MonQueryRouter implements QueryRouter {

        private final ChatModel model;

        private final QueryRouter routeurSources;

        private final boolean documentsLocauxDisponibles;

        private final ContentRetriever retrieverDocumentsLocaux;

        public MonQueryRouter(
                ChatModel model,
                QueryRouter routeurSources,
                boolean documentsLocauxDisponibles,
                ContentRetriever retrieverDocumentsLocaux) {

            this.model = model;
            this.routeurSources = routeurSources;

            this.documentsLocauxDisponibles =
                    documentsLocauxDisponibles;

            this.retrieverDocumentsLocaux =
                    retrieverDocumentsLocaux;
        }

        @Override
        public Collection<ContentRetriever> route(Query query) {

            if (estSalutation(query.text())) {

                System.out.println(
                        "Test 4 - Pas de RAG : " + query.text());

                return Collections.emptyList();
            }

            // Priorite aux documents locaux si demandes explicitement

            if (documentsLocauxDisponibles
                    && concerneDocumentLocal(query.text())) {

                System.out.println(
                        "Upload PDF - Recherche dans les documents locaux");

                return Collections.singletonList(
                        retrieverDocumentsLocaux);
            }

            String question = """
                    Tu es un classificateur de requetes.

                    Reponds oui si la requete concerne :

                    - Intelligence artificielle, machine learning,
                      LLM, fine-tuning, RAG, prompt engineering.
                    - Tourisme au Maroc, villes, monuments,
                      gastronomie marocaine.
                    - Questions relatives aux documents fournis.
                    - Documents PDF charges par l'utilisateur,
                      leurs contenus, resumes ou QCM.
                    - Actualites, evenements recents ou informations
                      factuelles necessitant une recherche Internet.

                    Pour les domaines couverts par les PDF,
                    reponds oui meme si tu connais deja la reponse.

                    Reponds non pour les salutations, remerciements,
                    calculs simples, demandes de traduction simples
                    et conversations sans besoin de recherche.

                    En cas de doute, reponds oui.

                    Reponds uniquement par oui ou non.
                    Ne reponds pas a la requete elle-meme.

                    Requete : %s
                    """.formatted(query.text());

            String reponse = model.chat(question);

            System.out.println(
                    "Test 4 - Question : " + query.text());

            System.out.println(
                    "Test 4 - Decision : " + reponse);

            if (reponse.trim().equalsIgnoreCase("non")) {

                System.out.println("Test 4 - Pas de RAG");

                return Collections.emptyList();

            } else {

                System.out.println("Test 4 - RAG active");

                return routeurSources.route(query);
            }
        }
    }

    private ContentRetriever creerContentRetriever(
            String nomDocument,
            EmbeddingModel embeddingModel) {

        // Phase 1 : ingestion du document

        DocumentParser documentParser =
                new ApacheTikaDocumentParser();

        Document document =
                ClassPathDocumentLoader.loadDocument(
                        nomDocument, documentParser);

        DocumentSplitter splitter =
                DocumentSplitters.recursive(600, 50);

        List<TextSegment> segments = splitter.split(document);

        Response<List<Embedding>> response =
                embeddingModel.embedAll(segments);

        List<Embedding> listeEmbedding = response.content();

        EmbeddingStore<TextSegment> embeddingStore =
                new InMemoryEmbeddingStore<>();

        embeddingStore.addAll(listeEmbedding, segments);

        System.out.println(
                nomDocument + " : " + segments.size() + " segments");

        // Phase 2 : recuperation des informations

        return EmbeddingStoreContentRetriever.builder()
                .embeddingStore(embeddingStore)
                .embeddingModel(embeddingModel)
                .maxResults(4)
                .minScore(0.5)
                .build();
    }

    public void setSystemRole(String systemRole) {

        this.systemRole = systemRole;

        this.chatMemory.clear();

        this.chatMemory.add(SystemMessage.from(systemRole));
    }

    public String envoyerRequete(String question) {

        return this.assistant.chat(question);
    }
}