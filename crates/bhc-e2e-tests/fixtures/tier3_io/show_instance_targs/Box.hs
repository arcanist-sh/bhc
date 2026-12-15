module Box (Box, box) where
data Box a = Box a [a]
box :: a -> [a] -> Box a
box = Box
instance Show a => Show (Box a) where
  showsPrec d (Box x xs) = showParen (d > 10) $ showString "Box " . showsPrec 11 x . showChar ' ' . showsPrec 11 xs
