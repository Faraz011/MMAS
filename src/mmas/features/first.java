interface Workable {
	void doWork();
}

abstract class Person {
	protected final String name;

	protected Person(String name) {
		this.name = name;
	}

	public String getName() {
		return name;
	}
}

class Worker extends Person implements Workable, Runnable {
	private final int taskCount;

	public Worker(String name, int taskCount) {
		super(name);
		this.taskCount = taskCount;
	}

	@Override
	public void doWork() {
		for (int i = 1; i <= taskCount; i++) {
			System.out.println(name + " is processing task " + i + " on " + Thread.currentThread().getName());
			try {
				Thread.sleep(300);
			} catch (InterruptedException e) {
				Thread.currentThread().interrupt();
				System.out.println(name + " was interrupted.");
				return;
			}
		}
		System.out.println(name + " finished all tasks.");
	}

	@Override
	public void run() {
		doWork();
	}
}

public class first {
	public static void main(String[] args) {
		Worker worker1 = new Worker("Alice", 5);
		Worker worker2 = new Worker("Bob", 5);

		Thread thread1 = new Thread(worker1, "Worker-Thread-1");
		Thread thread2 = new Thread(worker2, "Worker-Thread-2");

		thread1.start();
		thread2.start();

		try {
			thread1.join();
			thread2.join();
		} catch (InterruptedException e) {
			Thread.currentThread().interrupt();
			System.out.println("Main thread interrupted.");
		}

		System.out.println("All workers completed.");
	}
}
