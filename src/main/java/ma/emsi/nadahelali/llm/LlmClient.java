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
import jakarta.enterprise.context.Dependent;

import java.io.Serializable;
import java.util.Collection;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;

@Dependent
public class LlmClient implements Serializable {

    private String systemRole;
    private Assistant assistant;
    private ChatMemory chatMemory;

    public LlmClient() {

        String cle = System.getenv("GEMINI_KEY");

        ChatModel model = GoogleGenAiChatModel.builder()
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

        // Test 5 : recherche sur Internet avec Tavily

        WebSearchEngine webSearchEngine =
                TavilyWebSearchEngine.builder()
                        .apiKey(System.getenv("TAVILY_KEY"))
                        .build();

        ContentRetriever webContentRetriever =
                WebSearchContentRetriever.builder()
                        .webSearchEngine(webSearchEngine)
                        .maxResults(3)
                        .build();

        // Routage entre les deux PDF et Internet

        Map<ContentRetriever, String> descriptions = Map.of(

                retrieverRag,
                "Document sur l'intelligence artificielle, "
                        + "les LLM, le fine-tuning, le RAG "
                        + "et le prompt engineering.",

                retrieverTourisme,
                "Document sur le tourisme au Maroc, "
                        + "les villes touristiques, les monuments "
                        + "et la gastronomie marocaine.",

                webContentRetriever,
                "Recherche sur Internet pour les actualites, "
                        + "les informations recentes, les evenements "
                        + "et les questions factuelles non couvertes "
                        + "par les documents PDF."
        );

        QueryRouter routeurSources =
                new LanguageModelQueryRouter(model, descriptions);

        // Test 4 : eviter les recherches inutiles

        QueryRouter queryRouter =
                new MonQueryRouter(model, routeurSources);

        // Test 2 : transformation de la question

        QueryTransformer compressingTransformer =
                CompressingQueryTransformer.builder()
                        .chatModel(model)
                        .build();

        QueryTransformer queryTransformer = query -> {

            if (estSalutation(query.text())) {
                return Collections.singletonList(query);
            }

            return compressingTransformer.transform(query);
        };

        // Combinaison des fonctionnalites

        RetrievalAugmentor retrievalAugmentor =
                DefaultRetrievalAugmentor.builder()
                        .queryTransformer(queryTransformer)
                        .queryRouter(queryRouter)
                        .build();

        this.chatMemory =
                MessageWindowChatMemory.withMaxMessages(20);

        this.assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(chatMemory)
                .retrievalAugmentor(retrievalAugmentor)
                .build();
    }

    // Identification des salutations simples

    private static boolean estSalutation(String texte) {

        String question = texte.toLowerCase(Locale.ROOT)
                .replaceAll("[\\p{Punct}]+", "")
                .trim();

        return question.matches(
                "bonjour|bonsoir|salut|hello|hi|merci|au revoir"
        );
    }

    // Test 4 : routeur personnalise

    private static class MonQueryRouter implements QueryRouter {

        private final ChatModel model;
        private final QueryRouter routeurSources;

        public MonQueryRouter(
                ChatModel model,
                QueryRouter routeurSources) {

            this.model = model;
            this.routeurSources = routeurSources;
        }

        @Override
        public Collection<ContentRetriever> route(Query query) {

            if (estSalutation(query.text())) {

                System.out.println(
                        "Test 4 - Pas de RAG : " + query.text());

                return Collections.emptyList();
            }

            String question = """
                    Tu es un classificateur de requetes.

                    Reponds oui si la requete concerne :

                    - Intelligence artificielle, machine learning,
                      LLM, fine-tuning, RAG, prompt engineering.
                    - Tourisme au Maroc, villes, monuments,
                      gastronomie marocaine.
                    - Questions relatives aux documents fournis.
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

        System.out.println(nomDocument
                + " : " + segments.size() + " segments");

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