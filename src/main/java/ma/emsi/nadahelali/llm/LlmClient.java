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
import dev.langchain4j.rag.query.router.LanguageModelQueryRouter;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.rag.query.transformer.CompressingQueryTransformer;
import dev.langchain4j.rag.query.transformer.QueryTransformer;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import jakarta.enterprise.context.Dependent;

import java.io.Serializable;
import java.util.List;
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

        Map<ContentRetriever, String> descriptions = Map.of(
                retrieverRag,
                "Document sur l'intelligence artificielle, les LLM, le fine-tuning et le RAG.",

                retrieverTourisme,
                "Document sur le tourisme au Maroc, les villes touristiques et la gastronomie marocaine."
        );

        QueryRouter queryRouter =
                new LanguageModelQueryRouter(model, descriptions);

        // Test 2 : transformation de la question

        QueryTransformer queryTransformer =
                CompressingQueryTransformer.builder()
                        .chatModel(model)
                        .build();

        // Combinaison de la transformation et du routage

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