import asyncio

from storage_manager import create_storage_manager


async def main():
    storage = create_storage_manager(storage_path='vector')
    
    # Файли вже додано, не потрібно додавати знову
    """result = await storage.add_files(["local_vector/prompts.pdf", "local_vector/1.docx", "local_vector/2.docx", "local_vector/3.docx"])
    print(f"Додано файлів: {result}")"""

    """files = await storage.list_files_simple()
    print(f"Файли у сховищі: {files}")"""

    # Індекс вже створено, не потрібно перебудовувати
    """rebuild_result = await storage.rebuild_index()
    print(f"Rebuild result: {rebuild_result}")"""

    results = await storage.search("які елементи є в договорі")
    print(f"Знайдено: {len(results)} результатів")

    for index, result in enumerate(results):
        res = f"""
        index: {index}
        filename: {result["metadata"]['filename']} 
        chunk_id: {result["metadata"]['chunk_id']}
        chunk_text: {result["metadata"]['chunk_text']}

        """
        print(res)

    """delete_file = await storage.remove_file("2.docx")
    print(delete_file)"""




if __name__ == "__main__":
    asyncio.run(main())