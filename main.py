import streamlit as st
from pinecone import Pinecone, ServerlessSpec
import ollama
import time

st.set_page_config(page_title="Offline Local RAG", page_icon="🦙", layout="wide")
st.title("🦙 Local Restaurant RAG with Ollama & Pinecone")
st.markdown("This version runs embeddings and generation locally on your PC!")

# 1. Setup Clients
if 'pinecone_client' not in st.session_state:
    st.session_state.pinecone_client = Pinecone()

INDEX_NAME = "local-restaurant-reviews"


# 2. Setup Pinecone Index (With Nomic's specific dimension)
@st.cache_resource
def setup_pinecone():
    pc = st.session_state.pinecone_client
    if INDEX_NAME not in [idx.name for idx in pc.list_indexes()]:
        st.info("🛠️ Creating a new index for local vectors...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=768,  # Nomic's embedding dimension
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
        time.sleep(5)
    return pc.Index(INDEX_NAME)


index = setup_pinecone()

REVIEWS_DATASET = [
    # --- TACO HEAVEN (Street Food, Casual, Busy) ---
    {"id": "taco_1", "restaurant": "Taco Heaven", "review": "Incredible spicy beef tacos! The salsa has the perfect kick. However, the seating is strictly outdoors and it gets packed on Friday nights."},
    {"id": "taco_2", "restaurant": "Taco Heaven", "review": "The food is decent but the line was wrapping around the block. We waited 40 minutes just for two chicken tacos. Not worth the hype standing in the heat."},
    {"id": "taco_3", "restaurant": "Taco Heaven", "review": "Best late-night street food vibe in the city. The loaded nachos are huge and cheap. Grab a spot on the benches if you can find one!"},
    {"id": "taco_4", "restaurant": "Taco Heaven", "review": "The fish tacos were soggy and lacked flavor. I do not understand why this place is always so crowded. Terrible parking too."},
    {"id": "taco_5", "restaurant": "Taco Heaven", "review": "Perfect spot to grab a quick, cheap bite before hitting the bars. The carnitas are juicy and full of flavor."},

    # --- PASTA PALACE (Romantic, High-end, Italian) ---
    {"id": "pasta_1", "restaurant": "Pasta Palace", "review": "The truffle mushroom pasta is to die for. Very quiet, romantic atmosphere with dim lighting. Absolutely perfect for an anniversary."},
    {"id": "pasta_2", "restaurant": "Pasta Palace", "review": "Way too overpriced for the portion sizes. I left hungry after spending a fortune on a tiny plate of ravioli. The quiet music was nice, but the value is just not there."},
    {"id": "pasta_3", "restaurant": "Pasta Palace", "review": "Superb wine list and authentic Italian flavors. It's very calm and formal inside, so don't come in casual clothes."},
    {"id": "pasta_4", "restaurant": "Pasta Palace", "review": "The carbonara was way too salty and swimming in oil. Highly disappointing given the expensive price tag and fancy decor."},
    {"id": "pasta_5", "restaurant": "Pasta Palace", "review": "Flawless service. The waiter recommended a fantastic pairing. The tiramisu at the end was the highlight of our date night."},

    # --- THE BURGER JOINT (Loud, Fun, Groups) ---
    {"id": "burger_1", "restaurant": "The Burger Joint", "review": "Huge portions and cheap double cheeseburgers. Loud rock music playing, definitely a fun, high-energy vibe for a big group of friends."},
    {"id": "burger_2", "restaurant": "The Burger Joint", "review": "The burgers are so greasy the bun falls apart. If you want a quiet place to chat, do not come here. You have to yell over the music to be heard."},
    {"id": "burger_3", "restaurant": "The Burger Joint", "review": "Amazing loaded fries and thick chocolate milkshakes. The staff is super energetic and fast. Great spot to hang out on the weekend."},
    {"id": "burger_4", "restaurant": "The Burger Joint", "review": "The patty was dry and overcooked. Plus, the floor was sticky and the tables weren't cleaned properly. Won't be coming back."},
    {"id": "burger_5", "restaurant": "The Burger Joint", "review": "Classic diner feel with a modern twist. The bacon arcade burger is massive. Perfect hangover food!"},

    # --- GREEN GARDEN (Vegan, Bright, Aesthetic) ---
    {"id": "green_1", "restaurant": "Green Garden", "review": "Completely vegan menu. The jackfruit pulled 'pork' bowls are amazing. Super bright, aesthetic interior with lots of hanging plants. Great for Instagram."},
    {"id": "green_2", "restaurant": "Green Garden", "review": "Beautiful place but the service was incredibly slow. We waited an hour for our salads, and the waiter forgot our drinks twice. Avoid if you are in a rush."},
    {"id": "green_3", "restaurant": "Green Garden", "review": "The plant-based burgers here actually taste better than real meat. It's a very calm, brightly lit space that is great for reading or working on a laptop."},
    {"id": "green_4", "restaurant": "Green Garden", "review": "The food was completely bland and overpriced. Just because it is vegan doesn't mean it shouldn't have seasoning! Disappointing experience."},
    {"id": "green_5", "restaurant": "Green Garden", "review": "Best matcha latte and avocado toast in town. The outdoor patio is dog-friendly, which is a huge plus for morning weekend visits."},

    # --- SUSHI ZEN (Traditional Japanese, Calm, Expensive) ---
    {"id": "sushi_1", "restaurant": "Sushi Zen", "review": "Incredibly fresh sashimi and specialty rolls. Very traditional and calm Japanese atmosphere. Excellent green tea, but it is definitely on the expensive side."},
    {"id": "sushi_2", "restaurant": "Sushi Zen", "review": "The chef was actually rude when we asked for spicy mayo. They are very strict about eating sushi 'the right way' here. Ruined the night for our family."},
    {"id": "sushi_3", "restaurant": "Sushi Zen", "review": "High quality fish that melts in your mouth. There are no fusion rolls here, just pure traditional sushi. Sit at the bar for the best experience."},
    {"id": "sushi_4", "restaurant": "Sushi Zen", "review": "The rolls were falling apart and the rice was hard. For these high prices, I expected much better quality and presentation."},
    {"id": "sushi_5", "restaurant": "Sushi Zen", "review": "An absolute hidden gem. It is quiet, peaceful, and the omakase menu is worth every single penny. Perfect for a quiet solo dinner."},

    # --- THE ROASTED BEAN (Hipster Coffee Shop, Pastries, Work-friendly) ---
    {"id": "coffee_1", "restaurant": "The Roasted Bean", "review": "The cold brew is smooth and the pastries are baked fresh daily. Plenty of power outlets and fast Wi-Fi make it the perfect spot to get some remote work done."},
    {"id": "coffee_2", "restaurant": "The Roasted Bean", "review": "They charge extra for oat milk and the line is always out the door. The baristas act like they are too cool to serve you. Way too hipster for me."},
    {"id": "coffee_3", "restaurant": "The Roasted Bean", "review": "Cozy atmosphere with comfortable couches and indie music playing softly. Their almond croissants are absolutely legendary."},
    {"id": "coffee_4", "restaurant": "The Roasted Bean", "review": "My latte was lukewarm and tasted burnt. There were no available tables because people just sit there on laptops all day. Not a good spot for a quick chat."},
    {"id": "coffee_5", "restaurant": "The Roasted Bean", "review": "Great lighting and aesthetic decor. It's a bit noisy during the morning rush, but overall a solid place for a morning study session."},

    # --- CURRY CORNER (Authentic Indian, Spicy, Family-owned) ---
    {"id": "curry_1", "restaurant": "Curry Corner", "review": "The butter chicken and garlic naan are out of this world. It is a small, family-owned place with incredibly warm and welcoming service."},
    {"id": "curry_2", "restaurant": "Curry Corner", "review": "Be careful with the spice levels! I ordered 'medium' and it was so incredibly hot I couldn't even finish my meal. The flavors are good, but proceed with caution."},
    {"id": "curry_3", "restaurant": "Curry Corner", "review": "Generous portion sizes and very reasonable prices. The interior is a bit dated, but the food speaks for itself. Best takeout in the area."},
    {"id": "curry_4", "restaurant": "Curry Corner", "review": "The chicken in my curry was tough and dry, and the naan was burnt at the edges. Disappointing experience given the great reviews online."},
    {"id": "curry_5", "restaurant": "Curry Corner", "review": "They have fantastic vegetarian options! The paneer tikka masala was rich and flavorful. It feels like a cozy home-cooked meal every time."},

    # --- THE SMOKEHOUSES (BBQ, Heavy food, Casual, Outdoor) ---
    {"id": "bbq_1", "restaurant": "The Smokehouse", "review": "The beef brisket is so tender it falls apart with a fork. Great rustic, casual vibe with picnic tables. Their homemade BBQ sauce is the star of the show."},
    {"id": "bbq_2", "restaurant": "The Smokehouse", "review": "The food sits heavy and is incredibly greasy. I felt sluggish for the rest of the day. Plus, the outdoor seating area had way too many flies."},
    {"id": "bbq_3", "restaurant": "The Smokehouse", "review": "Huge platters that are great for sharing with a group. The pulled pork sandwiches are top-tier. Get there early before they run out of ribs!"},
    {"id": "bbq_4", "restaurant": "The Smokehouse", "review": "The ribs were dry and lacked that smoky flavor. The mac and cheese side was also completely bland and watery. Not worth the price."},
    {"id": "bbq_5", "restaurant": "The Smokehouse", "review": "Great value for the amount of meat you get. It is messy and loud, but that is exactly what you want from a proper local BBQ joint."},

    # --- OCEAN BREEZE (Seafood, Views, Touristy, Fancy) ---
    {"id": "sea_1", "restaurant": "Ocean Breeze", "review": "Stunning waterfront views, especially during sunset. The lobster roll was packed with fresh meat and buttery goodness. Perfect for special occasions."},
    {"id": "sea_2", "restaurant": "Ocean Breeze", "review": "Total tourist trap. You are paying purely for the view. The seafood was average at best, and the drinks are massively overpriced."},
    {"id": "sea_3", "restaurant": "Ocean Breeze", "review": "The clam chowder is thick and creamy, and the patio is beautifully decorated. It's a classy spot, so dress up a bit!"},
    {"id": "sea_4", "restaurant": "Ocean Breeze", "review": "The service was terribly slow and dismissive. Our oysters arrived warm, which is a massive red flag. We ended up leaving before ordering mains."},
    {"id": "sea_5", "restaurant": "Ocean Breeze", "review": "A bit on the expensive side, but the fresh catch of the day was cooked to absolute perfection. Great spot to take out-of-town guests."},

    # --- THE DAILY GRIND (Brunch, Trendy, Pancakes) ---
    {"id": "brunch_1", "restaurant": "The Daily Grind", "review": "The absolute best bottomless mimosa brunch spot. The fluffy blueberry pancakes are massive and delicious. Very lively atmosphere on Sundays."},
    {"id": "brunch_2", "restaurant": "The Daily Grind", "review": "The wait time on weekends is ridiculous—over 2 hours for a table! The food is good, but no eggs benedict is worth standing outside that long for."},
    {"id": "brunch_3", "restaurant": "The Daily Grind", "review": "Super trendy interior with neon signs. The French toast is decadent and perfect for satisfying a sweet tooth. Great music playlist too."},
    {"id": "brunch_4", "restaurant": "The Daily Grind", "review": "The music is way too loud for a Sunday morning. I just wanted a quiet breakfast, but it felt like I was eating in a nightclub. My ears were ringing."},
    {"id": "brunch_5", "restaurant": "The Daily Grind", "review": "Great variety on the menu, including savory and sweet options. The chicken and waffles combo is highly recommended. Expect a wait, but it's worth it."}
]

# 3. Upsert Data using Local Embeddings
if st.sidebar.button("📤 Push Local Embeddings to Pinecone"):
    with st.spinner("Processing embeddings locally with Ollama..."):
        upsert_data = []
        for item in REVIEWS_DATASET:
            # Generate local embedding
            response = ollama.embed(
                model='nomic-embed-text',
                input=item["review"]
            )
            vector = response['embeddings'][0]

            upsert_data.append({
                "id": item["id"],
                "values": vector,
                "metadata": {
                    "restaurant": item["restaurant"],
                    "review": item["review"]
                }
            })

        index.upsert(vectors=upsert_data)
        st.sidebar.success(f"Pushed {len(upsert_data)} vectors!")

# 4. Local User Query & Retrieval
user_query = st.text_input("What kind of food are you looking for?")

if user_query:
    with st.spinner("Querying Pinecone & generating answer with Qwen..."):
        # Step A: Embed query locally
        query_response = ollama.embed(
            model='nomic-embed-text',
            input=user_query
        )
        query_vector = query_response['embeddings'][0]

        # Step B: Search Pinecone
        results = index.query(
            vector=query_vector,
            top_k=2,
            include_metadata=True
        )

        # Step C: Format context
        contexts = []
        for match in results["matches"]:
            contexts.append(f"- {match['metadata']['restaurant']}: {match['metadata']['review']}")

        context_text = "\n".join(contexts)
        prompt = (
            f"You are a local restaurant concierge. Based ONLY on the provided reviews below, "
            f"answer the user's query.\n\n"
            f"Context:\n{context_text}\n\n"
            f"User Query: {user_query}"
        )

        # Step D: Use local Qwen to generate answer
        llm_response = ollama.generate(
            model='qwen2.5',
            prompt=prompt
        )

        st.markdown("🤖 **AI Concierge Answer (Powered by Qwen):**")
        st.success(llm_response['response'])