def simple_ai_program(input_data):
    """
    A very simple rule-based AI program that makes a decision based on input.
    A person wrote every rule by hand: the program only looks for keywords.
    In a real AI, this logic would be much more complex, involving
    machine learning models, rules engines, or deep neural networks.
    """
    # Either word on its own is enough, so "It's hot today" also gets an answer.
    if "hot" in input_data.lower() or "sunny" in input_data.lower():
        return "It's a good day for ice cream!"
    elif "cold" in input_data.lower() or "rainy" in input_data.lower():
        return "Perhaps a hot cup of tea is in order."
    else:
        return "I'm not sure what to recommend. Tell me more!"

if __name__ == "__main__":
    print("--- Simple AI Program ---")
    print("Enter observations about the weather (e.g., 'It's hot and sunny').")
    print("Type 'exit' to stop.")

    while True:
        user_input = input("> ")
        if user_input.strip().lower() == 'exit':
            print("Exiting program.")
            break
        
        recommendation = simple_ai_program(user_input)
        print(f"AI says: {recommendation}")


