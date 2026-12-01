from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path(__file__).with_name("model.joblib")
SMALL_MAX_WEIGHT = 250
MEDIUM_MAX_WEIGHT = 500


def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)
    encoder = model.named_steps["preprocessing"].named_transformers_["species"]
    species_options = [str(species) for species in encoder.categories_[0]]
    if not species_options:
        raise ValueError("The trained model has no known fish species.")
    return model, species_options


def prompt_positive_number(message: str) -> float:
    while True:
        value = input(message).strip()
        try:
            number = float(value)
        except ValueError:
            print("Enter a number.")
            continue

        if number > 0:
            return number
        print("Enter a value greater than zero.")


def prompt_species(species_options: list[str]) -> str:
    options = ", ".join(species_options)
    while True:
        value = input(f"Fish species ({options}): ").strip()
        for species in species_options:
            if value.casefold() == species.casefold():
                return species
        print(f"Choose one of the known species: {options}")


def grade_weight(weight: float) -> str:
    if weight < SMALL_MAX_WEIGHT:
        return "Small"
    if weight < MEDIUM_MAX_WEIGHT:
        return "Medium"
    return "Large"


def main() -> None:
    model, species_options = load_model()
    print("Fish weight assistant")
    print("This model uses Length2 and Length3 (the dataset's Length and Diagonal).")

    species = prompt_species(species_options)
    length2 = prompt_positive_number("Length2: ")
    length3 = prompt_positive_number("Length3: ")
    height = prompt_positive_number("Height: ")
    width = prompt_positive_number("Width: ")

    features = pd.DataFrame(
        [
            {
                "Species": species,
                "Length": length2,
                "Diagonal": length3,
                "Height": height,
                "Width": width,
            }
        ]
    )
    predicted_weight = float(model.predict(features)[0])

    while True:
        print("\nChoose a feature:")
        print("1. Predict fish weight")
        print("2. Calculate meal portions")
        print("3. Classify fish size")
        print("0. Exit")
        choice = input("Choice: ").strip()

        if choice == "1":
            print(f"Predicted weight: {predicted_weight:.2f} g")
        elif choice == "2":
            serving_size = prompt_positive_number("Serving size in grams: ")
            portions = predicted_weight / serving_size
            full_portions = int(portions)
            portion_label = "portion" if full_portions == 1 else "portions"
            print(
                f"Estimated portions: {portions:.2f} "
                f"({full_portions} full {portion_label})"
            )
        elif choice == "3":
            grade = grade_weight(predicted_weight)
            print(f"Size grade: {grade}")
            print(
                f"Summary: A {grade.lower()} {species} weighing "
                f"{predicted_weight:.2f} g. "
                f"Grades: Small <{SMALL_MAX_WEIGHT} g, Medium "
                f">={SMALL_MAX_WEIGHT} and <{MEDIUM_MAX_WEIGHT} g, "
                f"Large >= {MEDIUM_MAX_WEIGHT} g."
            )
        elif choice == "0":
            print("Goodbye.")
            break
        else:
            print("Choose 1, 2, 3, or 0.")


if __name__ == "__main__":
    main()