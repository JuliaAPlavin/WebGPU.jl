# The layout of isbits types, for code that moves values field by field.

"""`(offset, type)` of the primitive fields of `T`, recursively, in layout order."""
function leaves(@nospecialize(T::Type), offset::Int = 0)
    Base.issingletontype(T) && return Tuple{Int,DataType}[]
    isprimitivetype(T) && return [(offset, T)]
    mapreduce(vcat, 1:fieldcount(T); init = Tuple{Int,DataType}[]) do k
        leaves(fieldtype(T, k), offset + Int(fieldoffset(T, k)))
    end
end

"""Expression constructing a `T` at byte `offset`, its primitive fields read by `prim(offset, P)`."""
function construct(@nospecialize(T::Type), offset::Int, prim)
    Base.issingletontype(T) && return T.instance
    isprimitivetype(T) && return prim(offset, T)
    fields = [construct(fieldtype(T, k), offset + Int(fieldoffset(T, k)), prim) for k in 1:fieldcount(T)]
    T <: Tuple ? Expr(:call, tuple, fields...) : Expr(:new, T, fields...)
end

"""Expressions accessing the primitive fields of `v::T`, with their offsets and types."""
function fieldpaths(@nospecialize(T::Type), v, offset::Int = 0)
    Base.issingletontype(T) && return Tuple{Int,DataType,Any}[]
    isprimitivetype(T) && return [(offset, T, v)]
    mapreduce(vcat, 1:fieldcount(T); init = Tuple{Int,DataType,Any}[]) do k
        fieldpaths(fieldtype(T, k), :(getfield($v, $k)), offset + Int(fieldoffset(T, k)))
    end
end
