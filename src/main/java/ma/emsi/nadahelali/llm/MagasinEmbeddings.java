package ma.emsi.nadahelali.llm;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentParser;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import jakarta.faces.view.ViewScoped;

import java.io.InputStream;
import java.io.Serializable;
import java.util.List;

/**
 * Classe pour stocker les embeddings des segments.
 */
@ViewScoped
public class MagasinEmbeddings implements Serializable {

    private EmbeddingStore<TextSegment> embeddingStore;
    private EmbeddingModel embeddingModel;

    public MagasinEmbeddings() {
        this.embeddingStore = new InMemoryEmbeddingStore<>();
        this.embeddingModel = new AllMiniLmL6V2EmbeddingModel();
    }

    public EmbeddingStore<TextSegment> getEmbeddingStore() {
        return embeddingStore;
    }

    public EmbeddingModel getEmbeddingModel() {
        return embeddingModel;
    }

    /**
     * Stocker les embeddings des segments.
     *
     * @param inputStream le flux d'entrée du document
     * dont les segments doivent être stockés.
     */
    public void ajouter(InputStream inputStream) {

        DocumentParser parser = new ApacheTikaDocumentParser();

        // Création du Document
        Document documentPdf = parser.parse(inputStream);

        ajouterDocument(documentPdf);
    }

    /**
     * Ajouter les chunks d'un document dans le magasin d'embeddings.
     *
     * @param document le document à ajouter
     */
    public void ajouterDocument(Document document) {

        // Découpage du document en segments
        DocumentSplitter splitter =
                DocumentSplitters.recursive(600, 50);

        List<TextSegment> segments = splitter.split(document);

        // Calcul des embeddings
        List<Embedding> embeddings =
                embeddingModel.embedAll(segments).content();

        // Ajout dans la base de données vectorielle
        embeddingStore.addAll(embeddings, segments);

        System.out.println(
                "Upload PDF - " + segments.size()
                        + " segments ajoutes au magasin d'embeddings."
        );
    }
}