from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def build_order_features(
    data: dict[str, DataFrame],
    labeled_orders: DataFrame
) -> DataFrame:
    """
    Construit les variables prédictives disponibles
    au moment de l'approbation de la commande.

    Les dates de livraison et les informations postérieures
    à l'approbation ne sont jamais utilisées comme features.
    """

    # --------------------------------------------------
    # 1. Informations temporelles de la commande
    # --------------------------------------------------

    orders = (
        labeled_orders
        .withColumn(
            "purchase_timestamp",
            F.to_timestamp("order_purchase_timestamp")
        )
        .filter(F.col("purchase_timestamp").isNotNull())
        .filter(F.col("approval_timestamp").isNotNull())
        .withColumn(
            "approval_hour",
            F.hour("approval_timestamp")
        )
        .withColumn(
            "approval_day_of_week",
            F.dayofweek("approval_timestamp")
        )
        .withColumn(
            "approval_month",
            F.month("approval_timestamp")
        )
        .withColumn(
            "purchase_to_approval_minutes",
            (
                F.unix_timestamp("approval_timestamp")
                - F.unix_timestamp("purchase_timestamp")
            ) / 60.0
        )
    )

    # --------------------------------------------------
    # 2. Enrichissement des articles commandés
    # --------------------------------------------------

    items = data["items"]
    products = data["products"]
    sellers = data["sellers"]

    enriched_items = (
        items
        .join(
            products.select(
                "product_id",
                "product_category_name"
            ),
            on="product_id",
            how="left"
        )
        .join(
            sellers.select(
                "seller_id",
                "seller_state"
            ),
            on="seller_id",
            how="left"
        )
    )

    # --------------------------------------------------
    # 3. Agrégation des informations par commande
    # --------------------------------------------------

    item_features = (
        enriched_items
        .groupBy("order_id")
        .agg(
            F.count("*").alias("item_count"),
            F.countDistinct("seller_id").alias("seller_count"),
            F.countDistinct(
                "product_category_name"
            ).alias("product_category_count"),
            F.countDistinct(
                "seller_state"
            ).alias("seller_state_count"),
            F.sum("price").alias("items_total_price"),
            F.sum("freight_value").alias("total_freight_value")
        )
    )

    # --------------------------------------------------
    # 4. Informations géographiques du client
    # --------------------------------------------------

    customer_features = (
        data["customers"]
        .select(
            "customer_id",
            "customer_state"
        )
        .dropDuplicates(["customer_id"])
    )

    # --------------------------------------------------
    # 5. Assemblage du dataset final
    # --------------------------------------------------

    dataset = (
        orders
        .join(
            item_features,
            on="order_id",
            how="left"
        )
        .join(
            customer_features,
            on="customer_id",
            how="left"
        )
    )

    numeric_features = [
        "item_count",
        "seller_count",
        "product_category_count",
        "seller_state_count",
        "items_total_price",
        "total_freight_value"
    ]

    for column in numeric_features:
        dataset = dataset.withColumn(
            column,
            F.coalesce(F.col(column), F.lit(0))
        )

    dataset = dataset.withColumn(
        "customer_state",
        F.coalesce(
            F.col("customer_state"),
            F.lit("UNKNOWN")
        )
    )

    # --------------------------------------------------
    # 6. Sélection stricte des colonnes autorisées
    # --------------------------------------------------

    feature_columns = [
        "order_id",
        "approval_timestamp",
        "is_delayed",
        "approval_hour",
        "approval_day_of_week",
        "approval_month",
        "purchase_to_approval_minutes",
        "customer_state",
        "item_count",
        "seller_count",
        "product_category_count",
        "seller_state_count",
        "items_total_price",
        "total_freight_value"
    ]

    final_dataset = dataset.select(*feature_columns)

    print("Dataset de features construit.")
    print("Nombre de commandes :", final_dataset.count())
    print("Nombre de colonnes :", len(final_dataset.columns))

    return final_dataset