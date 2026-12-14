package ma.emsi.nadahelali.jsf;

import ma.emsi.nadahelali.llm.LlmClient;
import ma.emsi.nadahelali.llm.MagasinEmbeddings;
import jakarta.faces.application.FacesMessage;
import jakarta.faces.context.FacesContext;
import jakarta.faces.model.SelectItem;
import jakarta.faces.view.ViewScoped;
import jakarta.inject.Inject;
import jakarta.inject.Named;
import jakarta.servlet.http.Part;

import java.io.InputStream;
import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Backing bean pour la page JSF index.xhtml.
 */
@Named
@ViewScoped
public class Bb implements Serializable {

    private String roleSysteme;

    private boolean roleSystemeChangeable = true;

    private List<SelectItem> listeRolesSysteme;

    private String question;

    private String reponse;

    private StringBuilder conversation = new StringBuilder();

    @Inject
    private LlmClient llmClient;

    @Inject
    private FacesContext facesContext;

    // Upload de fichiers PDF

    @Inject
    private MagasinEmbeddings magasinEmbeddings;

    private transient Part fichier;

    private String messagePourChargementFichier;

    public Bb() {
    }

    public Part getFichier() {
        return fichier;
    }

    public void setFichier(Part fichier) {
        this.fichier = fichier;
    }

    public String getMessagePourChargementFichier() {
        return messagePourChargementFichier;
    }

    /**
     * Téléchargement de fichier PDF qui est ajouté
     * dans la base de données vectorielle.
     */
    public void upload() {

        if (this.fichier == null) {
            messagePourChargementFichier =
                    "Veuillez sélectionner un fichier PDF.";
            return;
        }

        try {

            String nomFichier = fichier.getSubmittedFileName();

            if (nomFichier == null ||
                    !nomFichier.toLowerCase(Locale.ROOT).endsWith(".pdf")) {

                messagePourChargementFichier =
                        "Seuls les fichiers PDF sont acceptés.";
                return;
            }

            if (fichier.getSize() == 0) {

                messagePourChargementFichier =
                        "Le fichier est vide.";
                return;
            }

            if (fichier.getSize() > 10 * 1024 * 1024) {

                messagePourChargementFichier =
                        "La taille maximale autorisée est de 10 Mo.";
                return;
            }

            // Vérification de la signature du PDF

            try (InputStream inputStream = fichier.getInputStream()) {

                byte[] signature = inputStream.readNBytes(5);

                if (!java.util.Arrays.equals(
                        signature,
                        new byte[]{37, 80, 68, 70, 45})) {

                    messagePourChargementFichier =
                            "Le fichier sélectionné n'est pas un PDF valide.";
                    return;
                }
            }

            // Chargement dans le magasin d'embeddings

            try (InputStream inputStream = fichier.getInputStream()) {

                magasinEmbeddings.ajouter(inputStream);
            }

            llmClient.activerDocumentsLocaux();

            messagePourChargementFichier =
                    "Fichier " + nomFichier
                            + " chargé avec succès. Il est disponible pour le RAG.";

            System.out.println(
                    "Upload PDF - Fichier charge : " + nomFichier);

        } catch (Exception e) {

            messagePourChargementFichier =
                    "Erreur lors du chargement du fichier PDF.";

            e.printStackTrace();

        } finally {

            try {
                fichier.delete();
            } catch (Exception e) {
                System.err.println(
                        "Impossible de supprimer le fichier temporaire.");
            }

            fichier = null;
        }
    }

    public String getRoleSysteme() {
        return roleSysteme;
    }

    public void setRoleSysteme(String roleSysteme) {
        this.roleSysteme = roleSysteme;
    }

    public boolean isRoleSystemeChangeable() {
        return roleSystemeChangeable;
    }

    public String getQuestion() {
        return question;
    }

    public void setQuestion(String question) {
        this.question = question;
    }

    public String getReponse() {
        return reponse;
    }

    public void setReponse(String reponse) {
        this.reponse = reponse;
    }

    public String getConversation() {
        return conversation.toString();
    }

    public void setConversation(String conversation) {
        this.conversation = new StringBuilder(conversation);
    }

    /**
     * Envoie la question au LLM.
     */
    public String envoyer() {

        if (question == null || question.isBlank()) {

            FacesMessage message = new FacesMessage(
                    FacesMessage.SEVERITY_ERROR,
                    "Texte question vide",
                    "Il manque le texte de la question");

            facesContext.addMessage(null, message);

            return null;
        }

        if (this.conversation.isEmpty()) {

            this.llmClient.setSystemRole(this.roleSysteme);

            this.roleSystemeChangeable = false;
        }

        this.reponse =
                this.llmClient.envoyerRequete(this.question);

        afficherConversation();

        return null;
    }

    /**
     * Pour un nouveau chat.
     */
    public String nouveauChat() {
        return "index";
    }

    /**
     * Pour afficher la conversation dans le textArea.
     */
    private void afficherConversation() {

        this.conversation
                .append("== User:\n")
                .append(question)
                .append("\n== Serveur:\n")
                .append(reponse)
                .append("\n");
    }

    public List<SelectItem> getRolesSysteme() {

        if (this.listeRolesSysteme == null) {

            this.listeRolesSysteme = new ArrayList<>();

            String role = """
                    You are a helpful assistant. You help the user to find the information they need.
                    If the user type a question, you answer it.
                    """;

            this.listeRolesSysteme.add(
                    new SelectItem(role, "Assistant"));

            role = """
                    You are an interpreter. You translate from English to French and from French to English.
                    If the user type a French text, you translate it into English.
                    If the user type an English text, you translate it into French.
                    If the text contains only one to three words, give some examples of usage of these words in English.
                    """;

            this.listeRolesSysteme.add(
                    new SelectItem(role, "Traducteur Anglais-Français"));

            role = """
                    Your are a travel guide. If the user type the name of a country or of a town,
                    you tell them what are the main places to visit in the country or the town
                    are you tell them the average price of a meal.
                    """;

            this.listeRolesSysteme.add(
                    new SelectItem(role, "Guide touristique"));
        }

        return this.listeRolesSysteme;
    }
}