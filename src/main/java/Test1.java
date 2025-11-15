import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.loader.FileSystemDocumentLoader;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitter;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.inprocess.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.model.googleai.GoogleAiGeminiChatModel;
import dev.langchain4j.model.response.Response; // Import de Response
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.EmbeddingStoreContentRetriever;
import dev.langchain4j.store.embedding.InMemoryEmbeddingStore;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.retriever.ContentRetriever;

import java.net.URI;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import java.util.Scanner;

/**
 * Implémentation du RAG "Naïf" ou "Simple" avec toutes les étapes 
 * d'ingestion et de récupération explicitement définies.
 * L'objectif est de s'affranchir du AiServices.ingest pour un contrôle total.
 */
public class Test1 {

    public static void main(String[] args) {
        // --- 0. Initialisation des modèles ---
        String geminiKey = System.getenv("GEMINI_KEY");
        if (geminiKey == null || geminiKey.isEmpty()) {
            System.err.println("ERREUR : La variable d'environnement GEMINI_KEY n'est pas définie.");
            return;
        }

        // Modèle de Chat (Gemini)
        ChatModel chatModel = GoogleAiGeminiChatModel.builder()
                .apiKey(geminiKey)
                .modelName("gemini-1.5-flash-latest")
                .build();

        // Modèle d'Embedding (All-MiniLM-L6-v2)
        EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();

        // Magasin d'Embeddings en mémoire (non persistant)
        EmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();

        try {
            // --- Phase 1 : Enregistrement des Embeddings (Ingestion explicite) ---
            System.out.println("--- Phase 1: Ingestion des documents ---");

            // 1. Récupération du Path du fichier PDF (dans src/main/resources)
            String fileName = "rag-course-material.pdf"; // Nom du fichier de support de cours
            URI resourceUri = Test1.class.getClassLoader().getResource(fileName).toURI();
            Path documentPath = Paths.get(resourceUri);

            // 2. Création du Parser (Apache Tika pour les PDF)
            ApacheTikaDocumentParser parser = new ApacheTikaDocumentParser();

            // 3. Chargement du Document
            Document document = FileSystemDocumentLoader.loadDocument(documentPath, parser);
            System.out.println("Document chargé: " + document.metadata().get("file_name"));

            // 4. Création et utilisation du DocumentSplitter (Découpage en morceaux)
            // 300 tokens par segment, 30 tokens de chevauchement
            DocumentSplitter splitter = DocumentSplitters.recursive(300, 30);

            List<TextSegment> segments = splitter.split(document);
            System.out.println("Document découpé en " + segments.size() + " segments.");

            // 5. Création des Embeddings
            System.out.println("Création des embeddings (encodage des segments)...");
            // Utilisation de embedAll qui retourne une Response, puis content() pour les embeddings
            Response<List<Embedding>> embeddingResponse = embeddingModel.embedAll(segments);
            List<Embedding> embeddings = embeddingResponse.content();

            // 6. Ajout des Embeddings et Segments dans le magasin
            embeddingStore.addAll(embeddings, segments);
            System.out.println("Embeddings enregistrés avec succès dans l'InMemoryEmbeddingStore.");

            // --- Phase 2 : Utilisation des Embeddings (Récupération & Chat) ---
            System.out.println("\n--- Phase 2: Récupération et Dialogue ---");

            // 1. Création du ContentRetriever (Récupérateur)
            ContentRetriever<TextSegment> retriever = EmbeddingStoreContentRetriever.builder()
                    .embeddingStore(embeddingStore) // Magasin d'embeddings
                    .embeddingModel(embeddingModel) // Modèle utilisé pour encoder la question de l'utilisateur
                    .maxResults(2) // Récupère les 2 segments les plus pertinents
                    .minScore(0.5) // Score de similarité minimum requis
                    .build();

            // 2. Création de l'Assistant (AiServices)
            Assistant assistant = AiServices.builder(Assistant.class)
                    .chatModel(chatModel)
                    // Ajout d'une mémoire pour 10 messages
                    .chatMemory(MessageWindowChatMemory.withMaxMessages(10))
                    // Ajout du ContentRetriever pour le RAG
                    .contentRetriever(retriever)
                    .build();

            // 3. Boucle de questions/réponses
            Scanner scanner = new Scanner(System.in);
            String question;
            System.out.println("\nAssistant RAG prêt. Posez vos questions sur le document (tapez 'exit' pour quitter) :");

            while (true) {
                System.out.print("\nUtilisateur: ");
                question = scanner.nextLine();

                if (question.equalsIgnoreCase("exit")) {
                    break;
                }

                // Envoi de la question
                String reponse = assistant.chat(question);

                System.out.println("\nAssistant (Réponse RAG):");
                System.out.println(reponse);
            }

            scanner.close();

        } catch (Exception e) {
            System.err.println("\nUne erreur fatale est survenue lors de l'exécution du RAG.");
            e.printStackTrace();
        }
    }
}