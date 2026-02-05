import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class AIAssistant:
    def __init__(self):
        self.knowledge_base = {
            "What is osteoporosis?": "Osteoporosis is a bone disease that occurs when the body loses too much bone, makes too little bone, or both. As a result, bones become weak and may break from a fall or, in serious cases, from sneezing or minor bumps.",
            "What are the symptoms?": "Osteoporosis is often called a 'silent disease' because you cannot feel your bones weakening. Breaking a bone is often the first sign of osteoporosis. Other symptoms may include back pain caused by a fractured or collapsed vertebra, loss of height over time, and a stooped posture.",
            "How can I prevent osteoporosis?": "You can help keep your bones strong and slow down bone loss by: Eating a diet rich in calcium and vitamin D, doing weight-bearing exercise, not smoking, and limiting alcohol intake.",
            "What foods are good for bones?": "Good foods for bone health include dairy products (milk, yogurt, cheese), leafy green vegetables (kale, broccoli), fish with soft bones (canned salmon, sardines), and calcium-fortified foods (soymilk, cereal).",
            "What exercises should I do?": "Weight-bearing exercises are best for your bones. These include walking, hiking, jogging, climbing stairs, playing tennis, and dancing. Resistance exercises like lifting weights are also beneficial.",
            "What is a T-score?": "A T-score is a number that shows how much your bone mass differs from the bone mass of an average healthy 30-year-old adult. A score of -1.0 or above is normal. A score between -1.0 and -2.5 suggests osteopenia. A score of -2.5 or below indicates osteoporosis.",
            "Is osteoporosis curable?": "There is no complete cure for osteoporosis, but proper treatment can help protect and strengthen your bones. Treatments include medications, lifestyle changes, and fall prevention strategies.",
            "What is the difference between osteopenia and osteoporosis?": "Osteopenia is a condition where bone mineral density is lower than normal but not low enough to be classified as osteoporosis. It is considered a precursor to osteoporosis.",
            "Can men get osteoporosis?": "Yes, while it is more common in women, men can also get osteoporosis. Risk factors for men include age, family history, usage of certain medications (like corticosteroids), and low testosterone levels.",
            "How often should I get a bone density test?": "The frequency depends on your risk factors. Women over 65 and men over 70 are generally recommended to screen. If you have risk factors, your doctor might recommend earlier or more frequent testing."
        }
        self.questions = list(self.knowledge_base.keys())
        self.vectorizer = TfidfVectorizer().fit(self.questions)
        self.question_vectors = self.vectorizer.transform(self.questions)

    def get_response(self, user_query):
        """Finds the best matching answer for the user query."""
        user_query_vec = self.vectorizer.transform([user_query])
        similarities = cosine_similarity(user_query_vec, self.question_vectors).flatten()
        best_match_index = np.argmax(similarities)
        
        # Threshold for relevance
        if similarities[best_match_index] < 0.2:
            return "I'm sorry, I don't have specific information about that. I recommend consulting a medical professional for advice specific to your condition. You can ask me about symptoms, prevention, diet, or T-scores."
            
        return self.knowledge_base[self.questions[best_match_index]]

if __name__ == "__main__":
    ai = AIAssistant()
    print(ai.get_response("What should I eat?"))
