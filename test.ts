function getProperty<T, K extends keyof T>(user: T, key: K): T[K]{
    return user[key];
}

const user = { id: 1, name: "Alice" };

getProperty(user, "name"); // "Alice"
getProperty(user, "id");   // 1