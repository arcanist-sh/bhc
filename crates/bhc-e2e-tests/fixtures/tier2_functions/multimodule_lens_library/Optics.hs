{-# LANGUAGE RankNTypes #-}
module Optics where
newtype Const a b = Const { getConst :: a }
instance Functor (Const a) where fmap _ (Const a) = Const a
instance Monoid a => Applicative (Const a) where
  pure _ = Const mempty
  Const a <*> Const b = Const (a <> b)
newtype Identity a = Identity { runIdentity :: a }
instance Functor Identity where fmap f (Identity a) = Identity (f a)
type Lens s t a b = forall f. Functor f => (a -> f b) -> s -> f t
type Lens' s a = Lens s s a a
type Traversal s a = forall f. Applicative f => (a -> f a) -> s -> f s
view :: Lens' s a -> s -> a
view l = getConst . l Const
over :: Lens s t a b -> (a -> b) -> s -> t
over l f = runIdentity . l (Identity . f)
lens :: (s -> a) -> (s -> a -> s) -> Lens' s a
lens get set f s = fmap (set s) (f (get s))
_1 :: Lens (a, c) (b, c) a b
_1 f (a, c) = fmap (\b -> (b, c)) (f a)
_2 :: Lens (c, a) (c, b) a b
_2 f (c, a) = fmap (\b -> (c, b)) (f a)
toListOf :: Traversal s a -> s -> [a]
toListOf t = getConst . t (\a -> Const [a])
data Sh = Sh { runSh :: forall a. Show a => a -> String, tag :: Int }
newtype NT f g = NT { runNT :: forall a. f a -> g a }
data Chunk = Chunk Int (forall a. Num a => a -> a)
sq :: (forall a. Num a => a -> a) -> (Int, Double) -> (Int, Double)
sq f (a, b) = (f a, f b)
