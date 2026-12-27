{-# LANGUAGE DeriveTraversable #-}
module A where
data Tree a = Leaf | Node (Tree a) a (Tree a) deriving (Show, Functor, Foldable, Traversable)
data Rose a = Rose a [Rose a] deriving (Show, Functor, Foldable, Traversable)
newtype Box a = Box { unBox :: a } deriving (Show, Functor, Foldable, Traversable)
data P e a = P e (Maybe a) deriving (Show, Functor, Foldable, Traversable)
