SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CreationDate<='2014-02-09 07:56:03'::timestamp AND p.PostTypeId=2 AND u.Views>=0;
