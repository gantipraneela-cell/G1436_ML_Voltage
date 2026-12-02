import java.util.Scanner;
import java.io.*;

public class ListingFiles {

    public static void main(String[] args) {

        String path;
        Scanner read = new Scanner(System.in);

        System.out.print("Enter the root directory name: ");
        path = read.next() + "\\";

        File f = new File(path);

        if (!f.exists() || !f.isDirectory()) {
            printLine();
            System.out.println("Root directory does not exist!");
            printLine();
        } else {
            String ch = "y";

            while (ch.equalsIgnoreCase("y")) {
                printFiles(path);

                System.out.print(
                    "Do you want to open any sub-directory (Y/N): "
                );
                ch = read.next();

                if (ch.equalsIgnoreCase("y")) {
                    System.out.print("Enter the sub-directory name: ");
                    path = path + read.next() + "\\";

                    File f2 = new File(path);

                    if (!f2.exists() || !f2.isDirectory()) {
                        printLine();
                        System.out.println(
                            "The sub-directory does not exist!"
                        );
                        printLine();

                        int lastIndex = path.lastIndexOf("\\");
                        path = path.substring(0, lastIndex);
                    }
                }
            }
        }

        System.out.println("***** Program Closed *****");
        read.close();
    }

    public static void printFiles(String path) {
        System.out.println("Current Location: " + path);

        File f = new File(path);
        File[] filesList = f.listFiles();

        if (filesList != null) {
            for (File file : filesList) {
                if (file.isFile()) {
                    System.out.println("   " + file.getName());
                } else {
                    System.out.println("> " + file.getName());
                }
            }
        }
    }

    public static void printLine() {
        System.out.println("--------------------------------");
    }
}
