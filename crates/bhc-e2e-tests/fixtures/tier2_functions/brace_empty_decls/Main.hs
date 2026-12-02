-- Empty declarations in an explicit-brace class or instance body
-- (`where { ; {-# INLINE f #-} ; … }`, as vector's CPP macros expand).
class C a where { ; f :: a -> Int ; ; g :: a -> Int ; g _ = 0 ; }
instance C Bool where { ; {-# INLINE f #-} ; f True = 1 ; f False = 2 ; }
instance C Char where { f _ = 7 }
main :: IO ()
main = print (f True, g False, f (toEnum 65 :: Char))
