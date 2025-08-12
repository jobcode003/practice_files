import mysql.connector as connector
mydb=connector.connect(
    host="localhost",
    user="root",
    passwd="",
    database="pythondb"
)
my_cursor=mydb.cursor()
#my_cursor.execute("CREATE TABLE tbname(name VARCHAR(50),age INT(255))")
#sql="INSERT INTO tbname(name,age) VALUES (%s,%s)"
#vals=[
 #   ("james",23),
  # ("joh",36)
#]
#my_cursor.executemany(sql,vals)
#my_cursor.execute("ALTER TABLE tbname ADD  COLUMN id int PRIMARY KEY AUTO_INCREMENT")
my_cursor.execute("select name,age from tbname")
result=my_cursor.fetchall()
for x in result:
    if x==("james",23):
        print("well")
   
mydb.commit()

