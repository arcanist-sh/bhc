module Shape (Shape, box, Labelled, label) where

-- An abstract type with a hand-written show, and one whose instance has a
-- context and defines only showsPrec (the default show comes from it).
data Shape = Box Int Int

box :: Int -> Int -> Shape
box = Box

instance Show Shape where
  show (Box w h) = "box " ++ show w ++ "x" ++ show h

data Labelled i = Labelled (i, i) Int

label :: (i, i) -> Int -> Labelled i
label = Labelled

instance Show i => Show (Labelled i) where
  showsPrec p (Labelled b n) =
    showParen (p > 10) $ showString "labelled " . showsPrec 11 b . showChar ' ' . showsPrec 11 n
