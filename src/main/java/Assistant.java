public interface Assistant {

    /**
     * Envoie un message utilisateur à l'assistant.
     * @param userMessage Le message de l'utilisateur.
     * @return La réponse du LLM.
     */
    String chat(String userMessage);
}