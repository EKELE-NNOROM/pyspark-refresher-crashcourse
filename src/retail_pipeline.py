from pyspark.sql import SparkSession
from pyspark.sql.functions import col, trim, when, sum, avg, count
from pyspark.sql.types import DataType, StructType, StructField, StringType, IntegerType, DoubleType

def create_spark():
    return (
        SparkSession.builder
        .appName("Retail Sales Pipeline")
        .getOrCreate()
    )

def read_data(spark):
    order_schema = StructType([
        StructField("order_id", StringType(), True),
        StructField("customer_id", StringType(), True),
        StructField("product_id", StringType(), True),
        StructField("order_date", StringType(), True),
        StructField("status", StringType(), True),
        StructField("quantity", IntegerType(), True),
    ])

    customer_schema = StructType([
        StructField("customer_id", StringType(), True),
        StructField("customer_name", StringType(), True),
        StructField("region", StringType(), True),
        StructField("signup_date", StringType(), True),
    ])

    products_schema = StructType([
        StructField("product_id", StringType(), True),
        StructField("product_name", StringType(), True),
        StructField("category", StringType(), True),
        StructField("price", DoubleType(), True),
    ])

    orders = (
        spark.read
        .option("header", True)
        .schema(order_schema)
        .csv("data/raw/orders.csv")
             )

    customers = (
        spark.read
        .option("header", True)
        .schema(customer_schema)
        .csv("data/raw/customers.csv")
             )

    products = (
        spark.read
        .option("header", True)
        .schema(products_schema)
        .csv("data/raw/products.csv")
             )
    
    return orders, customers, products



def inspect_data(orders, customers, products):
    print("Orders")
    orders.printSchema()
    orders.show(5, truncate=False)


    print("Customers")
    customers.printSchema()
    customers.show(5, truncate=False)


    print("Products")
    products.printSchema()
    products.show(5, truncate=False)
    

def trim_all_string_columns(df):
    string_columns = [field.name for field in df.schema.fields if isinstance(field.dataType, StringType)]

    for string_col in string_columns:
        df = (
        df
        .withColumn(string_col, trim(col(string_col)))
        )
    
    return df

def clean_data(orders, customers, products):
    orders_clean = (
        trim_all_string_columns(orders)
        .dropDuplicates(["order_id"])
    )
    customers_clean = trim_all_string_columns(customers)
    products_clean = trim_all_string_columns(products)

    return orders_clean, customers_clean, products_clean

def filter_orders(orders):
    return orders.filter(col("status") == "COMPLETE")

def join_data(orders, customers, products):
    joined = (
        orders
        .join(customers, on="customer_id", how="left")
        .join(products, on="product_id", how="left")
    )
    return joined


def transform_data(df):
    transformed = (
        df
        .withColumn("sales_quantity", col("quantity") * col("price"))
        .withColumn("high_value_order",
                    when(col("sales_quantity") >= 100, 1).otherwise(0)
        )
    )

    return transformed

def aggregate_data(df):
    summary = (
        df.groupBy("region", "category")
        .agg(
            sum("sales_quantity").alias("total_sales"),
            avg("sales_quantity").alias("avg_sales"),
            count("order_id").alias("order_count")
        )
        .orderBy("region", "category")
    )
    return summary


def data_quality_check(df):
    print(f"Null customer_id count: {df.filter(col('customer_id').isNull()).count()}")
    print(f"Null product_id count: {df.filter(col('product_id').isNull()).count()}")
    print(f"Null region count: {df.filter(col('region').isNull()).count()}")
    print(f"Null category count: {df.filter(col('category').isNull()).count()}")

    print("Duplicate order_id check")
    (
        df.groupBy("order_id")
        .agg(count("order_id").alias("order_count"))
        .filter(col("order_count") > 1)
        .show()
    )

def write_output(summary):
    (
        summary.write
        .mode("overwrite")
        .parquet("data/curated/sales_summary")
    )


def main():
    spark = create_spark()
    print("Here")
    orders, customers, products = read_data(spark)

    inspect_data(orders, customers, products)

    orders, customers, products = clean_data(orders, customers, products)

    orders = filter_orders(orders)

    joined = join_data(orders, customers, products)
    transformed = transform_data(joined)

    print("Transformed Data")
    transformed.show(truncate=False)

    data_quality_check(transformed)

    summary = aggregate_data(transformed)

    # write_output(summary)

    spark.stop()

    print("DONE!")

if __name__ == "__main__":
    main()